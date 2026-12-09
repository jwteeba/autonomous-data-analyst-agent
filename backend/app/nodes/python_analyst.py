from __future__ import annotations

import time

import numpy as np
import pandas as pd
from app.state import AgentState


def _descriptive_stats(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include=[np.number])
    out = {}
    for col in numeric.columns:
        s = numeric[col].dropna()
        if len(s) == 0:
            continue
        out[col] = {
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "p25": round(float(s.quantile(0.25)), 2),
            "p75": round(float(s.quantile(0.75)), 2),
        }
    return out


def _correlation(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include=[np.number]).dropna(axis=0)
    if numeric.shape[1] < 2 or len(numeric) < 5:
        return {}
    corr = numeric.corr(numeric_only=True).round(3)
    # Flag the strongest non-trivial correlations for the insight generator
    pairs = []
    cols = corr.columns.tolist()
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= 0.3:
                pairs.append({"a": a, "b": b, "r": float(r)})
    pairs.sort(key=lambda p: -abs(p["r"]))
    return {"matrix": corr.to_dict(), "notable_pairs": pairs[:8]}


def _trend_regression(df: pd.DataFrame, date_col: str, value_col: str) -> dict | None:
    if date_col not in df.columns or value_col not in df.columns:
        return None
    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce", format="mixed")
    d = d.dropna()
    if len(d) < 10:
        return None
    monthly = d.set_index(date_col)[value_col].resample("MS").sum()
    if len(monthly) < 4:
        return None

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Holt's linear (trend-aware) smoothing; add seasonal_periods + seasonal="add"
    # if you have ≥ 2 full seasonal cycles in the data.
    fit = ExponentialSmoothing(
        monthly,
        trend="add",
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)

    forecast_values = fit.forecast(3)
    future_index = forecast_values.index

    # Approximate 95% CI via in-sample residual std
    resid_std = float(fit.resid.std())
    t_mult = 1.96
    ci_half = t_mult * resid_std

    return {
        "monthly_series": {
            str(k.date()): round(float(v), 2) for k, v in monthly.items()
        },
        "forecast_next_3_months": {
            str(k.date()): round(float(v), 2)
            for k, v in zip(future_index, forecast_values)
        },
        "forecast_95ci_half_width": round(ci_half, 2),
        "smoothing_level": round(float(fit.params["smoothing_level"]), 4),
        "smoothing_trend": round(float(fit.params["smoothing_trend"]), 4),
        "aic": round(float(fit.aic), 2),
        "method": "Holt's double exponential smoothing (trend-aware); "
        "add seasonal_periods + seasonal='add' for seasonal data.",
    }


async def python_analyst_node(state: AgentState) -> AgentState:
    t0 = time.time()
    trace = state.get("trace", [])
    plan = state.get("plan", {})

    if not (plan.get("needs_stats") or plan.get("needs_forecast") or True):
        # descriptive stats are cheap and almost always useful; only skip
        # the heavier trend/forecast work if the planner said it's not needed
        trace.append({"node": "python_analyst", "duration_ms": 0, "status": "skipped"})
        return {**state, "trace": trace}

    tool = (
        state["sql_tool"]
        if "sql_tool" in state
        else __import__("app.nodes.discovery", fromlist=["get_sql_tool"]).get_sql_tool(
            state["dataset_source"]
        )
    )
    df = tool.as_dataframe()

    result: dict = {"descriptive_stats": _descriptive_stats(df)}

    if plan.get("needs_stats", True):
        result["correlation"] = _correlation(df)

    if (
        plan.get("needs_forecast")
        or "revenue" in state["question"].lower()
        or "trend" in state["question"].lower()
    ):
        date_col = "order_date" if "order_date" in df.columns else None
        value_col = "revenue" if "revenue" in df.columns else None
        if date_col and value_col:
            trend = _trend_regression(df, date_col, value_col)
            if trend:
                result["trend_and_forecast"] = trend

    trace.append(
        {
            "node": "python_analyst",
            "duration_ms": round((time.time() - t0) * 1000, 1),
            "status": "ok",
            "detail": f"computed stats over {len(df)} rows; "
            f"keys={list(result.keys())}",
        }
    )
    return {**state, "python_result": result, "trace": trace}
