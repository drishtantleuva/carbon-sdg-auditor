"""Model the constructed Social-Impact index from carbon-credit project attributes.

The Social_Impact target is a composite index built during the research from SDG
alignment, emission reduction and proxy variables — so this model *decomposes*
the index (what drives it, via SHAP) rather than predicting an external outcome.
Cross-validated metrics are reported for honesty; high in-sample fit reflects the
index's internal structure.

Data: 161 voluntary carbon-credit projects from Drishtant Leuva's UTS master's
research (processed dataset; underlying project facts from public registries).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBRegressor

DATA = Path(__file__).parent / "data" / "project_details.csv"
SDG_COLS = [f"SDG_{i}" for i in range(1, 18)]
CATEG = ["region_name", "Scale", "Country Status"]
NUMER = ["DCR_norm", "CI_norm", "Annual Emission Reduction", "Estimated Job Count"]

SDG_NAMES = {
    1: "No poverty", 2: "Zero hunger", 3: "Good health", 4: "Quality education",
    5: "Gender equality", 6: "Clean water", 7: "Affordable energy",
    8: "Decent work", 9: "Industry & innovation", 10: "Reduced inequalities",
    11: "Sustainable cities", 12: "Responsible consumption", 13: "Climate action",
    14: "Life below water", 15: "Life on land", 16: "Peace & justice",
    17: "Partnerships",
}


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    for c in CATEG:
        df[c] = df[c].fillna("Unknown").astype(str)
    df[NUMER] = df[NUMER].fillna(0)
    return df


def _encode(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    feat = NUMER + SDG_COLS + CATEG
    combined = pd.concat([ref[feat], df[feat]], ignore_index=True)
    enc = pd.get_dummies(combined, columns=CATEG)
    return enc.iloc[len(ref):].reset_index(drop=True)


def train_model(seed: int = 42) -> dict:
    df = load_raw()
    X = _encode(df, df)
    y = np.log1p(df["Social_Impact"])  # log transform (as in the research) — heavy-tailed index
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    model = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.06,
                         subsample=0.9, colsample_bytree=0.85, random_state=seed)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    cv = cross_val_score(model, X, y, cv=5, scoring="r2")
    metrics = {
        "n": int(len(df)),
        "r2_holdout": float(r2_score(yte, pred)),
        "rmse_holdout": float(np.sqrt(mean_squared_error(yte, pred))),
        "r2_cv": float(cv.mean()),
        "r2_cv_std": float(cv.std()),
    }
    explainer = shap.TreeExplainer(model)
    return {"model": model, "explainer": explainer, "metrics": metrics,
            "columns": list(X.columns), "df": df}


def score(art: dict, row: dict) -> dict:
    df = pd.DataFrame([row])
    X = _encode(df, art["df"])[art["columns"]]
    pred = float(art["model"].predict(X)[0])
    expl = art["explainer"](X.astype(float))[0]
    contribs = sorted(zip(art["columns"], expl.values), key=lambda kv: kv[1], reverse=True)
    return {"pred": pred, "explanation": expl, "contribs": contribs}
