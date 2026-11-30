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
from fints.utils import PROJECT_ROOT, load_config

SMOKE = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")


def test_run_type_labels(main_cfg):
    implemented = ["zero", "expanding_mean", "always_up", "arima", "lstm"]
    with pytest.raises(NotImplementedError, match="transformer"):
        run.resolve_run(main_cfg, None, None)  # the Transformer is not implemented yet
    _, _, run_type, overrides = run.resolve_run(main_cfg, implemented, None)
    assert run_type == "debug" and overrides == {"models": implemented}
    _, years, run_type, _ = run.resolve_run(main_cfg, implemented, [2008, 2005])
    assert run_type == "debug" and years == [2005, 2008]
    assert run.resolve_run(SMOKE, implemented, None)[2] == "smoke"
    with pytest.raises(ValueError, match="configured test years"):
        run.resolve_run(main_cfg, implemented, [2004])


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
    models = ["zero", "expanding_mean", "always_up", "arima", "lstm"]
    seen = []

    run_dir = run.run_experiment(cfg, models, [1995, 1996], "smoke", {"models": models}, root=tmp_path,
                                 progress=lambda m, y, s: seen.append((m, y)))
    assert len(seen) == 10  # 5 models x 2 folds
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
    # 4 single-forecast models + LSTM (2 seeds + ensemble) per test day
    assert len(preds) == 7 * meta["n_test_days"]
    lstm_members = preds[preds["model"] == "lstm"].groupby("member")["seed"].unique()
    assert set(lstm_members.index) == {"seed", "ensemble"} and pd.isna(lstm_members["ensemble"]).all()
    assert set(preds.loc[preds["model"] != "lstm", "member"]) == {"single"}
    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert (metrics["run_type"] == "smoke").all() and "member" in metrics
    selected = json.loads((run_dir / "selected_hyperparameters.json").read_text())
    assert set(selected["arima"]) == set(selected["lstm"]) == {"1995", "1996"}
    history = pd.read_csv(run_dir / "training_history.csv")
    assert set(history["stage"]) == {"tuning", "final"} and set(history["seed"]) == {1, 2}
    assert meta["torch"]["device"] == "cpu" and meta["torch"]["num_threads"] >= 1

    again = run.run_experiment(cfg, models, [1995], "smoke", {}, root=tmp_path)
    assert again != run_dir and (run_dir / "predictions.csv").exists()  # earlier run untouched


@pytest.mark.skipif(not git_info(PROJECT_ROOT)["available"], reason="project is not a Git repository with commits")
def test_git_info_reads_commit_of_this_repository():
    info = git_info(PROJECT_ROOT)
    assert re.fullmatch(r"[0-9a-f]{40}", info["commit"]) and isinstance(info["dirty"], bool)


def test_git_info_outside_a_repository(tmp_path):
    assert git_info(tmp_path) == {"available": False, "reason": "not a Git repository"}
