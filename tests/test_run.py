"""Experiment runner: run-type labelling, output files, no overwriting, Git provenance."""

import copy
import json
import re

import pandas as pd
import pytest

import run
from conftest import make_data_cfg, make_raw
from fints.data import prepare_dataset
from fints.reproducibility import git_info
from fints.utils import KNOWN_MODELS, PROJECT_ROOT, load_config

SMOKE = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")


def test_run_type_labels(main_cfg):
    models, years, run_type, overrides = run.resolve_run(main_cfg, None, None)
    assert run_type == "final" and overrides == {}
    assert models == main_cfg["models"]["enabled"] and years == list(range(2005, 2026))
    subset = ["zero", "arima", "transformer"]
    _, _, run_type, overrides = run.resolve_run(main_cfg, subset, None)
    assert run_type == "debug" and overrides == {"models": subset}
    _, years, run_type, _ = run.resolve_run(main_cfg, None, [2008, 2005])
    assert run_type == "debug" and years == [2005, 2008]
    assert run.resolve_run(SMOKE, None, None)[2] == "smoke"
    with pytest.raises(ValueError, match="configured test years"):
        run.resolve_run(main_cfg, None, [2004])


def test_every_known_model_is_implemented_and_missing_ones_are_refused(main_cfg, monkeypatch):
    assert set(run.FORECASTERS) == set(KNOWN_MODELS)
    monkeypatch.delitem(run.FORECASTERS, "transformer")
    with pytest.raises(NotImplementedError, match="transformer"):
        run.resolve_run(main_cfg, None, None)


def test_run_directories_are_never_reused(tmp_path):
    first = run.create_run_dir(tmp_path, "smoke")
    second = run.create_run_dir(tmp_path, "smoke")
    assert first != second and first.exists() and second.exists()
    assert re.fullmatch(r"smoke-\d{8}-\d{6}(-\d+)?", first.name)


def test_run_experiment_writes_every_output(tmp_path, nn_cfg):
    raw = make_raw(n=900)
    data_cfg = make_data_cfg(raw)
    prepare_dataset(data_cfg, root=tmp_path, downloader=lambda *_: raw.copy())
    cfg = copy.deepcopy(nn_cfg)
    cfg.update(data=data_cfg, evaluation={"test_years": [1995, 1996]})
    models = ["zero", "expanding_mean", "always_up", "arima", "lstm", "transformer"]
    seen = []

    run_dir = run.run_experiment(cfg, models, [1995, 1996], "smoke", {"models": models}, root=tmp_path,
                                 progress=lambda m, y, s: seen.append((m, y)))
    assert len(seen) == 12  # 6 models x 2 folds
    expected = {"predictions.csv", "metrics.csv", "regime_counts.csv", "selected_hyperparameters.json",
                "arima_fits.csv", "training_history.csv", "config.yaml", "metadata.json",
                "data_hash.txt", "git_commit.txt"}
    assert expected <= {p.name for p in run_dir.iterdir()}

    meta = json.loads((run_dir / "metadata.json").read_text())
    assert meta["status"] == "complete" and meta["run_type"] == "smoke" and not meta["is_final_experiment"]
    assert meta["n_common_dates"] == meta["n_test_days"] and meta["failures"] == []
    assert (run_dir / "git_commit.txt").read_text().startswith("not available")  # tmp dir is not a repo
    assert (run_dir / "data_hash.txt").read_text().strip() == meta["data"]["sha256"]

    preds = pd.read_csv(run_dir / "predictions.csv")
    # 4 single-forecast models + 2 neural models x (2 seeds + ensemble) per test day
    assert len(preds) == 10 * meta["n_test_days"]
    neural = preds["model"].isin(["lstm", "transformer"])
    for name in ("lstm", "transformer"):
        members = preds[preds["model"] == name].groupby("member")["seed"].unique()
        assert set(members.index) == {"seed", "ensemble"} and pd.isna(members["ensemble"]).all()
    assert set(preds.loc[~neural, "member"]) == {"single"}
    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert (metrics["run_type"] == "smoke").all() and "member" in metrics
    selected = json.loads((run_dir / "selected_hyperparameters.json").read_text())
    assert set(selected["arima"]) == set(selected["lstm"]) == set(selected["transformer"]) == {"1995", "1996"}
    history = pd.read_csv(run_dir / "training_history.csv")
    assert set(history["stage"]) == {"tuning", "final"} and set(history["seed"]) == {1, 2}
    assert set(history["model"]) == {"lstm", "transformer"}
    assert meta["torch"]["device"] == "cpu" and meta["torch"]["num_threads"] >= 1

    again = run.run_experiment(cfg, models, [1995], "smoke", {}, root=tmp_path)
    assert again != run_dir and (run_dir / "predictions.csv").exists()  # earlier run untouched


@pytest.mark.skipif(not git_info(PROJECT_ROOT)["available"], reason="project is not a Git repository with commits")
def test_git_info_reads_commit_of_this_repository():
    info = git_info(PROJECT_ROOT)
    assert re.fullmatch(r"[0-9a-f]{40}", info["commit"]) and isinstance(info["dirty"], bool)


def test_git_info_outside_a_repository(tmp_path):
    assert git_info(tmp_path) == {"available": False, "reason": "not a Git repository"}
