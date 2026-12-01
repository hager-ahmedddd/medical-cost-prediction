"""Prediction helper for the Medical Insurance Cost project.

Takes RAW user input (age, sex, bmi, children, smoker, region), rebuilds the
exact same features used in Data_Preprocessing.ipynb, applies the saved
scaler/encoder, and returns the predicted yearly charges.
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

RAW_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]


@lru_cache(maxsize=1)
def load_artifacts():
    """Load model, scaler, encoder and feature config once."""
    return {
        "model": joblib.load(MODELS_DIR / "best_model.joblib"),
        "scaler": joblib.load(MODELS_DIR / "scaler.pkl"),
        "encoder": joblib.load(MODELS_DIR / "encoder.pkl"),
        "config": joblib.load(MODELS_DIR / "feature_config.pkl"),
    }


def _validate(raw: pd.DataFrame, encoder, cat_cols):
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    # The encoder uses handle_unknown="ignore", so a typo would pass silently.
    # Check the categories ourselves.
    for col, cats in zip(cat_cols, encoder.categories_):
        bad = set(raw[col].unique()) - set(cats)
        if bad:
            raise ValueError(f"Invalid value(s) {sorted(bad)} for '{col}'. "
                             f"Allowed: {list(cats)}")
    if (raw["age"] <= 0).any() or (raw["bmi"] <= 0).any():
        raise ValueError("age and bmi must be positive.")
    if (raw["children"] < 0).any():
        raise ValueError("children cannot be negative.")


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw rows -> the exact final feature matrix the model was trained on."""
    art = load_artifacts()
    cfg, scaler, encoder = art["config"], art["scaler"], art["encoder"]

    X = raw[RAW_COLUMNS].copy()
    _validate(X, encoder, cfg["categorical_features"])

    # Feature engineering (same as Data_Preprocessing.ipynb)
    X["bmi_obese"] = (X["bmi"] >= 30).astype(int)
    X["smoker_obese"] = ((X["smoker"] == "yes") & (X["bmi"] >= 30)).astype(int)
    X["age_sq"] = X["age"] ** 2

    num = pd.DataFrame(
        scaler.transform(X[cfg["numerical_features"]]),
        columns=cfg["numerical_features"], index=X.index,
    )
    cat = pd.DataFrame(
        encoder.transform(X[cfg["categorical_features"]]),
        columns=encoder.get_feature_names_out(), index=X.index,
    )
    final = pd.concat([num, X[cfg["binary_features"]], cat], axis=1)
    return final[cfg["final_columns"]]  # guarantee training column order


def predict_charges(data):
    """Predict yearly insurance charges.

    data: dict (one person) -> returns a float
          DataFrame (many people) -> returns a numpy array
    """
    single = isinstance(data, dict)
    raw = pd.DataFrame([data]) if single else data.copy()
    preds = load_artifacts()["model"].predict(build_features(raw))
    return float(preds[0]) if single else np.asarray(preds)


if __name__ == "__main__":
    example = {"age": 40, "sex": "male", "bmi": 32.0,
               "children": 2, "smoker": "yes", "region": "southeast"}
    print(f"Predicted charges: {predict_charges(example):,.0f}")