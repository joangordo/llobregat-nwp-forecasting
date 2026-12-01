"""The point forecast of the reference project (LightGBM + Ridge), fitted on any feature set.

Exactly the reference procedure (llobregat.probabilistic.fit_models, without the quantiles):

  1. LightGBM on the inner training years, stopped on the inner validation years.
  2. Source selection: a group of columns (a gauge, a rain gauge, a sub-basin...) is kept
     only if shuffling it on the inner validation makes the error worse.
  3. LightGBM refitted on all the training years with the kept sources.
  4. Ridge on the absolute change, penalty chosen on the inner validation, all features.
  5. Forecast = mean of LightGBM and Ridge.

The future rain forms its own groups (one per sub-basin and one for the basin) and goes
through the same selection: a future-rain group that does not help on the inner validation
years is dropped from LightGBM AND from Ridge, so at short lead times, where the forecast
is mostly noise, the model with rain can fall back to the model without rain. With
`keep_future_rain` they are always kept instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from llobregat_nwp.future_rain import PREFIX

FUTURE_RAIN_GROUP = "future_rain"


def group_of(col: str) -> str:
    from llobregat.analysis import feature_group

    if col.startswith(PREFIX):
        name = col[len(PREFIX) :].split("_next_")[0]
        name = "basin" if name.startswith("basin") else name
        return f"{FUTURE_RAIN_GROUP}:{name}"
    return feature_group(col)


def groups_of(cols: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in cols:
        out.setdefault(group_of(c), []).append(c)
    return out


@dataclass
class PointModel:
    lgbm: object
    ridge: object
    lgbm_cols: list[str]
    ridge_cols: list[str]
    importance: pd.DataFrame

    def predict(self, X: pd.DataFrame, q_now) -> pd.DataFrame:
        q = np.asarray(q_now, dtype=float)
        a = self.lgbm.predict(X[self.lgbm_cols], q)
        b = self.ridge.predict(X[self.ridge_cols], q)
        return pd.DataFrame({"lgbm": a, "ridge": b, "pred": (a + b) / 2}, index=X.index)


def fit_point(
    X: pd.DataFrame,
    y: pd.Series,
    q: pd.Series,
    masks: dict[str, np.ndarray],
    params: dict,
    max_rounds: int,
    keep_future_rain: bool = True,
) -> PointModel:
    """Fit on the rows of masks['train'] (inner split for early stopping and selection)."""
    from llobregat.models.forecasters import LGBMForecaster, RidgeForecaster
    from llobregat.selection import group_permutation_importance, select_groups

    base = (q.notna() & y.notna()).to_numpy()
    tr, itr, iv = (masks[k] & base for k in ("train", "inner_train", "inner_val"))
    feats = list(X.columns)
    g = LGBMForecaster(params=params, max_rounds=max_rounds)
    g.fit(X[itr], y[itr], q[itr], X[iv], y[iv], q[iv])
    q_iv = q[iv].to_numpy()
    groups = groups_of(feats)
    imp = group_permutation_importance(lambda Z: g.predict(Z, q_iv), X[iv], y[iv], groups)
    kept = set(select_groups(imp))
    if keep_future_rain:
        kept |= {k for k in groups if k.startswith(FUTURE_RAIN_GROUP)}
    cols = [c for c in feats if group_of(c) in kept]
    lgbm = LGBMForecaster(params=params).fit(X.loc[tr, cols], y[tr], q[tr], rounds=g.best_iteration)
    # Ridge uses every reference feature (as the reference) and only the kept future rain
    ridge_cols = [
        c for c in feats if not group_of(c).startswith(FUTURE_RAIN_GROUP) or group_of(c) in kept
    ]
    Xr = X[ridge_cols]
    ridge = RidgeForecaster(transform="delta")
    ridge.tune(Xr[itr], y[itr], q[itr], Xr[iv], y[iv], q[iv]).fit(Xr[tr], y[tr], q[tr])
    imp = imp.assign(kept=imp["group"].isin(kept))
    return PointModel(lgbm, ridge, cols, ridge_cols, imp)


def uses_future_rain(model: PointModel) -> bool:
    return any(
        group_of(c).startswith(FUTURE_RAIN_GROUP) for c in model.lgbm_cols + model.ridge_cols
    )
