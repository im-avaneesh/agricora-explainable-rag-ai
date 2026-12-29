"""Flask entry point: python app.py"""
# TensorFlow devices must be configured before anything else imports TensorFlow.
from services.tf_device_config import configure_tf_devices

configure_tf_devices()

import os

from flask import Flask, flash, redirect, render_template, url_for

from config import Config
from routes import register_routes
from services.history import History


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    app.config.update(overrides or {})
    if not app.config["SECRET_KEY"]:
        raise RuntimeError(
            "SECRET_KEY is not set. Add it to .env. Generate one with: "
            "python -c \"import secrets; print(secrets.token_hex(32))\"")
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["HEATMAP_FOLDER"], exist_ok=True)
    History(app.config["HISTORY_DB"])
    register_routes(app)

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("404.html"), 404

    @app.errorhandler(413)
    def too_large(_error):
        flash("The image is too large. The limit is 16 MB.", "danger")
        return redirect(url_for("diagnose.diagnose"))

    @app.errorhandler(500)
    def server_error(_error):
        return render_template("500.html"), 500

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=application.config["HOST"], port=application.config["PORT"],
                    debug=application.config["DEBUG"], use_reloader=False)
