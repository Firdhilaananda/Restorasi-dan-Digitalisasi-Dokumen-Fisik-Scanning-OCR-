"""Paket rute (Blueprint) untuk halaman web utama dan endpoint API."""

from __future__ import annotations

from flask import Flask

from routes.api_routes import api_bp
from routes.main_routes import main_bp


def register_blueprints(app: Flask) -> None:
    """Mendaftarkan seluruh Blueprint aplikasi ke instance Flask."""
    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp)
