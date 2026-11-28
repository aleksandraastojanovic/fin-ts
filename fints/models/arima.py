"""ARIMA(p, 0, q) with a constant on daily returns.

For each test year: fit every candidate order on all returns before the year, select the
lowest AIC among converged fits, then forecast one day ahead at a time. Each realised return
is appended to the model (parameters fixed) only after its forecast has been made.

Numerical settings (see configs/main.yaml): fits use returns in percent (`fit_scale` = 100),
which gives a better-conditioned likelihood; forecasts are converted back. Rescaling shifts
every candidate's AIC by the same constant, so the AIC reported here is on the original
return scale. statsmodels' "const" for d = 0 is the process mean (regression on a constant
with ARMA errors), so the constant is reported in percent units together with `fit_scale`.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from fints.evaluate import Fold, FoldResult


@dataclass
class CandidateFit:
    order: tuple[int, int, int]
    aic: float              # on the original return scale
    converged: bool
    warnings: list[str]
    error: str | None
    seconds: float
    results: Any = field(default=None, repr=False)


def _warning_texts(caught: list[warnings.WarningMessage]) -> list[str]:
    return sorted({f"{w.category.__name__}: {w.message}" for w in caught})


def fit_candidate(y_scaled: np.ndarray, order: tuple[int, int, int], trend: str,
                  maxiter: int, fit_scale: float) -> CandidateFit:
    """Fit one order; failures and warnings are recorded, never hidden or replaced."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = ARIMA(y_scaled, order=order, trend=trend).fit(method_kwargs={"maxiter": maxiter})
        except Exception as exc:  # recorded and excluded from selection
            return CandidateFit(order, float("nan"), False, _warning_texts(caught),
                                f"{type(exc).__name__}: {exc}", time.perf_counter() - start)
    retvals = res.mle_retvals or {}
    converged = bool(retvals.get("converged", False)) and np.all(np.isfinite(res.params))
    aic = float(res.aic - 2 * len(y_scaled) * np.log(fit_scale))
    return CandidateFit(order, aic, converged, _warning_texts(caught), None,
                        time.perf_counter() - start, res)


def select_order(fits: list[CandidateFit]) -> CandidateFit | None:
    """Lowest AIC among converged fits; ties go to the smaller order. None if nothing converged."""
    eligible = [f for f in fits if f.converged and f.error is None and np.isfinite(f.aic)]
    if not eligible:
        return None
    return min(eligible, key=lambda f: (f.aic, sum(f.order), f.order))


def sequential_forecasts(results: Any, actuals: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """One-step forecasts; each actual value is appended only after its forecast is made."""
    forecasts = np.empty(len(actuals))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i, value in enumerate(actuals):
            forecasts[i] = float(np.asarray(results.forecast(1))[0])
            if i < len(actuals) - 1:
                results = results.append(np.array([value]), refit=False)
    return forecasts, _warning_texts(caught)


def forecast_fold(returns: pd.Series, fold: Fold, cfg: dict[str, Any]) -> FoldResult:
    a = cfg["models"]["arima"]
    scale = float(a["fit_scale"])
    history = returns.loc[fold.final_train].to_numpy() * scale
    fits = [
        fit_candidate(history, (p, a["d"], q), a["trend"], a["maxiter"], scale)
        for p in a["p_values"]
        for q in a["q_values"]
    ]
    best = select_order(fits)
    log = [
        {
            "test_year": fold.test_year, "p": f.order[0], "d": f.order[1], "q": f.order[2],
            "aic": f.aic, "converged": f.converged, "selected": f is best,
            "warnings": " | ".join(f.warnings), "error": f.error, "seconds": round(f.seconds, 3),
        }
        for f in fits
    ]
    if best is None:
        return FoldResult.no_forecasts("ARIMA: no candidate order converged", log=log)

    forecasts, loop_warnings = sequential_forecasts(best.results, returns.loc[fold.test].to_numpy() * scale)
    selected = {
        "order": list(best.order),
        "trend": a["trend"],
        "aic": best.aic,
        "n_train": len(history),
        "fit_scale": scale,
        "params_fit_scale": dict(zip(best.results.model.param_names, map(float, best.results.params))),
        "fit_warnings": best.warnings,
        "forecast_warnings": loop_warnings,
    }
    return FoldResult.from_returns(pd.Series(forecasts / scale, index=fold.test), log=log, selected=selected)
