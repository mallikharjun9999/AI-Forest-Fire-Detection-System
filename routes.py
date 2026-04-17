"""
routes.py
---------
All Flask URL rules for the Forest Fire Detection app.
"""

import logging
from flask import Blueprint, render_template, request, jsonify, current_app

from src.predict import predict, validate_input, FEATURE_BOUNDS

logger = logging.getLogger(__name__)

main_bp = Blueprint("main", __name__)


# ─────────────────────────────────────────────────────────────────────────────
# GET  /   →  Home page with input form
# ─────────────────────────────────────────────────────────────────────────────
@main_bp.route("/", methods=["GET"])
def index():
    """Render the main prediction form."""
    bounds = {k: {"min": v[0], "max": v[1]} for k, v in FEATURE_BOUNDS.items()}
    return render_template("index.html", bounds=bounds)


# ─────────────────────────────────────────────────────────────────────────────
# POST /predict  →  JSON API prediction endpoint
# ─────────────────────────────────────────────────────────────────────────────
@main_bp.route("/predict", methods=["POST"])
def predict_endpoint():
    """
    Accept JSON or form-encoded data and return a prediction.

    JSON body example:
    {
        "FFMC": 90.6, "DMC": 35.4, "DC": 669.1, "ISI": 6.7,
        "temp": 18.0, "RH": 33,    "wind": 0.9,  "rain": 0.0
    }

    Response:
    {
        "success": true,
        "fire": true,
        "label": "Fire",
        "risk": "High",
        "probability": 73.4,
        "features": { ... }
    }
    """
    try:
        # Accept both JSON and form data
        if request.is_json:
            data = request.get_json(force=True)
        else:
            data = request.form.to_dict()

        logger.info("Received prediction request: %s", data)

        result = predict(data)
        return jsonify({"success": True, **result}), 200

    except ValueError as ve:
        logger.warning("Validation error: %s", ve)
        return jsonify({"success": False, "error": str(ve)}), 422

    except FileNotFoundError as fe:
        logger.error("Model not found: %s", fe)
        return jsonify({"success": False,
                        "error": "Model not trained yet. Run train_model.py first."}), 503

    except Exception as exc:
        logger.exception("Unexpected error during prediction.")
        return jsonify({"success": False, "error": f"Internal error: {exc}"}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /health  →  Simple health-check
# ─────────────────────────────────────────────────────────────────────────────
@main_bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "Forest Fire Detection"}), 200
