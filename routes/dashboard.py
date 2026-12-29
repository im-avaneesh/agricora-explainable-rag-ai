from flask import Blueprint, current_app, render_template

from services.history import History

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", **History(current_app.config["HISTORY_DB"]).stats())
