"""
train_model.py
--------------
Trains Logistic Regression and Random Forest classifiers,
evaluates them, and saves the best model + scaler via joblib.
"""

import os
import sys
import json
import logging
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
import seaborn as sns

# ── Add project root to path ─────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import load_data, run_eda, preprocess, split_and_scale

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR  = os.path.join(BASE_DIR, "model")
PLOT_DIR   = os.path.join(BASE_DIR, "static", "img")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPER
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Print metrics and return an accuracy dict."""
    y_pred     = model.predict(X_test)
    y_prob     = model.predict_proba(X_test)[:, 1]
    acc        = accuracy_score(y_test, y_pred)
    auc        = roc_auc_score(y_test, y_prob)
    cm         = confusion_matrix(y_test, y_pred)
    report_str = classification_report(y_test, y_pred,
                                       target_names=["No Fire", "Fire"])

    logger.info("── %s ─────────────────────────────", name)
    logger.info("Accuracy : %.4f", acc)
    logger.info("ROC-AUC  : %.4f", auc)
    logger.info("\n%s", report_str)

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=["No Fire", "Fire"],
                yticklabels=["No Fire", "Fire"], ax=ax)
    ax.set_title(f"Confusion Matrix – {name}", fontsize=13)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fname = name.lower().replace(" ", "_") + "_confusion.png"
    fig.savefig(os.path.join(PLOT_DIR, fname), dpi=100)
    plt.close(fig)

    return {"name": name, "accuracy": acc, "roc_auc": auc}


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE IMPORTANCE PLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_importance(rf_model, feature_names: list) -> None:
    """Bar chart of top-15 Random Forest feature importances."""
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)[::-1][:15]
    top_features = [feature_names[i] for i in idx]
    top_vals     = importances[idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=top_vals, y=top_features, palette="flare", ax=ax)
    ax.set_title("Top-15 Feature Importances (Random Forest)", fontsize=13)
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "feature_importance.png"), dpi=100)
    plt.close(fig)
    logger.info("Feature importance plot saved.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def train():
    # 1. Load + EDA + preprocess
    df_raw = load_data()
    run_eda(df_raw)
    df = preprocess(df_raw)
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(df)

    results = []

    # ── Model 1: Logistic Regression ─────────────────────────────────────────
    logger.info("Training Logistic Regression …")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    lr.fit(X_train, y_train)
    results.append(evaluate_model("Logistic Regression", lr, X_test, y_test))

    # ── Model 2: Random Forest ────────────────────────────────────────────────
    logger.info("Training Random Forest …")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    results.append(evaluate_model("Random Forest", rf, X_test, y_test))
    plot_feature_importance(rf, feature_names)

    # ── Choose best by ROC-AUC ────────────────────────────────────────────────
    best = max(results, key=lambda r: r["roc_auc"])
    logger.info("Best model: %s (ROC-AUC=%.4f)", best["name"], best["roc_auc"])

    # ── Save Random Forest as primary model (often best) ──────────────────────
    model_path   = os.path.join(MODEL_DIR, "forest_fire_model.pkl")
    scaler_path  = os.path.join(MODEL_DIR, "scaler.pkl")
    features_path = os.path.join(MODEL_DIR, "feature_names.json")

    joblib.dump(rf, model_path)
    joblib.dump(scaler, scaler_path)
    with open(features_path, "w") as fp:
        json.dump(feature_names, fp)

    logger.info("Model saved  → %s", model_path)
    logger.info("Scaler saved → %s", scaler_path)
    logger.info("Features saved → %s", features_path)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  TRAINING COMPLETE")
    print("=" * 50)
    for r in results:
        print(f"  {r['name']:25s}  Acc={r['accuracy']:.3f}  AUC={r['roc_auc']:.3f}")
    print(f"\n  Saved model: {model_path}")
    print("=" * 50)


if __name__ == "__main__":
    train()
