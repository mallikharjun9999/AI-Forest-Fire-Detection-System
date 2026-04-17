"""
predict.py
----------
Inference utilities: load the saved model & scaler, validate
inputs, and return a structured prediction result.
"""

import os
import json
import logging
import joblib
import numpy as np
import pandas as pd

# ── Logging ───────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH    = os.path.join(BASE_DIR, "model", "forest_fire_model.pkl")
SCALER_PATH   = os.path.join(BASE_DIR, "model", "scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "model", "feature_names.json")

# ── Core numeric features always expected from the UI form ────────────────────
CORE_FEATURES = ["FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain"]

# ── Valid bounds for input validation ─────────────────────────────────────────
FEATURE_BOUNDS = {
    "FFMC":  (18.7,  96.2),
    "DMC":   (1.1,   291.3),
    "DC":    (7.9,   860.6),
    "ISI":   (0.0,   56.1),
    "temp":  (-5.0,  55.0),
    "RH":    (0.0,   100.0),
    "wind":  (0.0,   30.0),
    "rain":  (0.0,   15.0),
}

# ── Risk thresholds ───────────────────────────────────────────────────────────
RISK_THRESHOLDS = {"Low": 0.35, "Medium": 0.60, "High": 1.01}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADER (singleton pattern)
# ─────────────────────────────────────────────────────────────────────────────
_model        = None
_scaler       = None
_feature_names = None


def _load_artifacts():
    """Load model, scaler, and feature list from disk (once)."""
    global _model, _scaler, _feature_names
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run  python src/train_model.py  first."
            )
        _model         = joblib.load(MODEL_PATH)
        _scaler        = joblib.load(SCALER_PATH)
        with open(FEATURES_PATH) as fp:
            _feature_names = json.load(fp)
        logger.info("Model artifacts loaded from %s", BASE_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# INPUT VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def validate_input(data: dict) -> dict:
    """
    Validate and coerce the raw input dict.

    Returns
    -------
    clean : dict  – numeric values for each feature
    Raises ValueError with a human-readable message on bad input.
    """
    errors = []
    clean  = {}

    for feat in CORE_FEATURES:
        raw = data.get(feat)
        if raw is None or str(raw).strip() == "":
            errors.append(f"'{feat}' is required.")
            continue
        try:
            val = float(raw)
        except (ValueError, TypeError):
            errors.append(f"'{feat}' must be a number (got: {raw!r}).")
            continue

        lo, hi = FEATURE_BOUNDS[feat]
        if not (lo <= val <= hi):
            errors.append(
                f"'{feat}' out of valid range [{lo}, {hi}] (got {val})."
            )
            continue

        clean[feat] = val

    if errors:
        raise ValueError(" | ".join(errors))

    return clean


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
def predict(raw_input: dict) -> dict:
    """
    Run end-to-end prediction for a single sample.

    Parameters
    ----------
    raw_input : dict
        Keys must include all CORE_FEATURES (FFMC, DMC, DC, ISI,
        temp, RH, wind, rain).

    Returns
    -------
    result : dict
        {
          "fire":        bool,
          "label":       "Fire" | "No Fire",
          "risk":        "Low" | "Medium" | "High",
          "probability": float  (0–100 %),
          "features":    dict   (cleaned inputs)
        }
    """
    _load_artifacts()

    # Validate
    clean = validate_input(raw_input)

    # Build feature vector aligned with training feature names
    # One-hot encoded month/day columns are set to 0 (neutral baseline)
    row = {f: 0.0 for f in _feature_names}
    for feat, val in clean.items():
        if feat in row:
            row[feat] = val

    X = pd.DataFrame([row], columns=_feature_names)
    X_sc = _scaler.transform(X)

    prob  = float(_model.predict_proba(X_sc)[0, 1])   # P(fire=1)
    label = "Fire" if prob >= 0.5 else "No Fire"

    # Risk bucket
    risk = "Low"
    for bucket, threshold in RISK_THRESHOLDS.items():
        if prob < threshold:
            risk = bucket
            break

    logger.info(
        "Prediction → label=%s  prob=%.3f  risk=%s", label, prob, risk
    )

    return {
        "fire":        prob >= 0.5,
        "label":       label,
        "risk":        risk,
        "probability": round(prob * 100, 2),
        "features":    clean,
    }
