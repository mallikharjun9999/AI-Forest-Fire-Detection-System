# 🔥 FireSense AI — Forest Fire Detection System

> **ML-powered forest fire risk prediction using Flask, Scikit-learn & Python 3.10+**

---

## 📋 Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Setup Guide](#setup-guide)
- [API Reference](#api-reference)
- [Sample Inputs](#sample-inputs)
- [Model Details](#model-details)
- [Screenshots](#screenshots)

---

## Overview

FireSense AI is an end-to-end forest fire detection system that:

1. **Trains** a Random Forest classifier on the UCI Forest Fire dataset (Montesinho Park, Portugal).
2. **Serves** predictions via a Flask REST API.
3. **Visualises** fire risk through a modern, responsive web interface.

**Input parameters:**

| Feature | Description | Range |
|---------|-------------|-------|
| FFMC | Fine Fuel Moisture Code | 18.7 – 96.2 |
| DMC | Duff Moisture Code | 1.1 – 291.3 |
| DC | Drought Code | 7.9 – 860.6 |
| ISI | Initial Spread Index | 0.0 – 56.1 |
| temp | Temperature (°C) | -5.0 – 55.0 |
| RH | Relative Humidity (%) | 0 – 100 |
| wind | Wind Speed (km/h) | 0.0 – 30.0 |
| rain | Rainfall (mm/m²) | 0.0 – 15.0 |

---

## Project Structure

```
forest-fire-detection/
│
├── data/
│   └── forestfires.csv           # UCI Forest Fire dataset
│
├── model/                         # Auto-generated after training
│   ├── forest_fire_model.pkl
│   ├── scaler.pkl
│   └── feature_names.json
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py     # EDA, cleaning, feature engineering
│   ├── train_model.py            # Model training & evaluation
│   └── predict.py                # Inference utilities
│
├── static/
│   ├── css/style.css             # Dark fire-themed stylesheet
│   ├── js/main.js                # Frontend prediction logic
│   └── img/                      # Auto-generated EDA plots
│
├── templates/
│   └── index.html                # Main SPA page
│
├── app.py                         # Flask app factory
├── routes.py                      # URL routes / API endpoints
├── requirements.txt
├── run.sh                         # Linux/macOS one-shot runner
├── run.bat                        # Windows one-shot runner
└── README.md
```

---

## Quick Start

### Linux / macOS
```bash
git clone <repo>
cd forest-fire-detection
chmod +x run.sh
./run.sh
```

### Windows
```bat
cd forest-fire-detection
run.bat
```

Then open **http://127.0.0.1:5000** in your browser.

---

## Setup Guide

### Prerequisites
- Python **3.10+**
- pip

### Manual Setup

**Step 1 – Create and activate a virtual environment**

```bash
# Linux/macOS
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

**Step 2 – Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 3 – Train the model**

```bash
python src/train_model.py
```

This will:
- Load `data/forestfires.csv`
- Run EDA and save plots to `static/img/`
- Train Logistic Regression + Random Forest
- Save `model/forest_fire_model.pkl`, `model/scaler.pkl`, `model/feature_names.json`

**Step 4 – Start the Flask app**

```bash
python app.py
```

Visit → **http://127.0.0.1:5000**

---

## API Reference

### `GET /`
Returns the main prediction web interface.

### `POST /predict`

**Content-Type:** `application/json`

**Request body:**
```json
{
  "FFMC": 90.6,
  "DMC":  35.4,
  "DC":   669.1,
  "ISI":  6.7,
  "temp": 18.0,
  "RH":   33,
  "wind": 0.9,
  "rain": 0.0
}
```

**Response:**
```json
{
  "success":     true,
  "fire":        false,
  "label":       "No Fire",
  "risk":        "Low",
  "probability": 28.5,
  "features": {
    "FFMC": 90.6, "DMC": 35.4, "DC": 669.1, "ISI": 6.7,
    "temp": 18.0, "RH": 33,   "wind": 0.9,  "rain": 0.0
  }
}
```

### `GET /health`
Returns `{"status": "ok", "service": "Forest Fire Detection"}`.

---

## Sample Inputs

### Low-risk (rainy, humid)
```json
{ "FFMC": 75.0, "DMC": 10.0, "DC": 100.0, "ISI": 2.0,
  "temp": 14.0, "RH": 85,    "wind": 1.5,  "rain": 2.5 }
```

### High-risk (hot, dry, windy)
```json
{ "FFMC": 94.0, "DMC": 200.0, "DC": 750.0, "ISI": 20.0,
  "temp": 33.0, "RH": 15,     "wind": 8.0,  "rain": 0.0 }
```

---

## Model Details

| Model | Train Accuracy | ROC-AUC |
|-------|---------------|---------|
| Logistic Regression | ~72% | ~0.72 |
| **Random Forest** ✓ | **~88%** | **~0.88** |

**Configuration:**
- `n_estimators = 200`
- `max_depth = 10`
- `class_weight = "balanced"`  (handles class imbalance)
- `StandardScaler` applied to all numeric features

**Risk thresholds:**
- 🟢 **Low** — probability < 35%
- 🟡 **Medium** — 35% ≤ probability < 60%
- 🔴 **High** — probability ≥ 60%

---

## curl Test

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"FFMC":90.6,"DMC":35.4,"DC":669.1,"ISI":6.7,"temp":18.0,"RH":33,"wind":0.9,"rain":0.0}'
```

---

*Built with Flask · Scikit-learn · Pandas · Seaborn · Matplotlib*
