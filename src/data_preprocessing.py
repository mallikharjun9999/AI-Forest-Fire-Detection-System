"""
data_preprocessing.py
----------------------
Handles all data loading, cleaning, feature engineering,
and EDA for the Forest Fire Detection project.
"""

import os
import logging
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "forestfires.csv")
PLOT_DIR   = os.path.join(BASE_DIR, "static", "img")
os.makedirs(PLOT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the UCI Forest Fire CSV and return a DataFrame."""
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Dataset shape: %s", df.shape)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. CLEAN & ENGINEER FEATURES
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe and engineer features.

    Steps
    -----
    1. Drop coordinate columns (X, Y) – not useful for prediction.
    2. One-hot encode 'month' and 'day'.
    3. Create binary target: fire = 1 if area > 0, else 0.
    4. Log-transform 'area' (kept for reference, not used as feature).
    """
    logger.info("Starting preprocessing …")

    df = df.copy()

    # 2a. Drop spatial coords
    df.drop(columns=["X", "Y"], inplace=True, errors="ignore")

    # 2b. One-hot encode categorical columns
    df = pd.get_dummies(df, columns=["month", "day"], drop_first=True)

    # 2c. Binary target
    df["fire"] = (df["area"] > 0).astype(int)

    # 2d. Drop raw area column (target is now 'fire')
    df.drop(columns=["area"], inplace=True, errors="ignore")

    logger.info("After preprocessing – shape: %s  |  fire=1 samples: %d",
                df.shape, df["fire"].sum())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. EDA PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def run_eda(df_raw: pd.DataFrame) -> None:
    """Generate and save EDA plots to static/img/."""
    logger.info("Generating EDA plots …")

    sns.set_theme(style="darkgrid", palette="muted")

    # ── 3a. Fire vs No-Fire class distribution ──────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    fire_label = (df_raw["area"] > 0).map({True: "Fire", False: "No Fire"})
    fire_label.value_counts().plot(kind="bar", ax=ax, color=["#e74c3c", "#2ecc71"],
                                   edgecolor="black")
    ax.set_title("Class Distribution: Fire vs No Fire", fontsize=14)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "class_distribution.png"), dpi=100)
    plt.close(fig)

    # ── 3b. Temperature distribution ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df_raw["temp"], kde=True, ax=ax, color="#e67e22", bins=20)
    ax.set_title("Temperature Distribution", fontsize=14)
    ax.set_xlabel("Temperature (°C)")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "temp_distribution.png"), dpi=100)
    plt.close(fig)

    # ── 3c. Correlation heatmap ──────────────────────────────────────────────
    numeric_cols = ["FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain"]
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df_raw[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "correlation_heatmap.png"), dpi=100)
    plt.close(fig)

    # ── 3d. Monthly fire count ───────────────────────────────────────────────
    month_order = ["jan","feb","mar","apr","may","jun",
                   "jul","aug","sep","oct","nov","dec"]
    fire_by_month = (
        df_raw[df_raw["area"] > 0]
        .groupby("month")
        .size()
        .reindex(month_order, fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    fire_by_month.plot(kind="bar", ax=ax, color="#c0392b", edgecolor="black")
    ax.set_title("Number of Fires per Month", fontsize=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Fire Count")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "fires_per_month.png"), dpi=100)
    plt.close(fig)

    # ── 3e. Wind vs Temperature scatter ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#e74c3c" if a > 0 else "#3498db" for a in df_raw["area"]]
    ax.scatter(df_raw["temp"], df_raw["wind"], c=colors, alpha=0.6,
               edgecolors="none", s=50)
    ax.set_title("Temperature vs Wind (Red = Fire)", fontsize=14)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Wind Speed (km/h)")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "temp_vs_wind.png"), dpi=100)
    plt.close(fig)

    logger.info("EDA plots saved to %s", PLOT_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT + SCALE
# ─────────────────────────────────────────────────────────────────────────────
def split_and_scale(df: pd.DataFrame):
    """
    Return X_train, X_test, y_train, y_test, scaler, feature_names.
    The scaler is fit on train data only.
    """
    y = df["fire"]
    X = df.drop(columns=["fire"])

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    logger.info("Train size: %d  |  Test size: %d", len(X_train), len(X_test))
    return X_train_sc, X_test_sc, y_train, y_test, scaler, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# 5. PIPELINE ENTRY-POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df_raw = load_data()
    run_eda(df_raw)
    df_clean = preprocess(df_raw)
    X_train, X_test, y_train, y_test, scaler, features = split_and_scale(df_clean)
    print("Preprocessing complete.")
    print(f"Features ({len(features)}): {features}")
