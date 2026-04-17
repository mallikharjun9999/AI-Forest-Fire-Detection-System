"""
app.py
------
Flask application factory and entry point for the
Forest Fire Detection system.

Usage
-----
    python app.py
    # or
    flask run
"""

import os
import logging
from flask import Flask

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# APPLICATION FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    # ── Secret key (use env var in production) ────────────────────────────────
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-forest-fire-secret")

    # ── Register blueprints ───────────────────────────────────────────────────
    from routes import main_bp
    app.register_blueprint(main_bp)

    logger.info("Flask app created. Registered blueprints: %s",
                [bp.name for bp in app.blueprints.values()])

    return app


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    logger.info("Starting Forest Fire Detection server on http://127.0.0.1:%d", port)
    app.run(host="0.0.0.0", port=port, debug=True)
