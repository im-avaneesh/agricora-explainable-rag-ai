from flask import Blueprint, current_app, render_template

from services.history import History

history_bp = Blueprint("history", __name__)


@history_bp.route("/history")
def history():
    return render_template("history.html", records=History(current_app.config["HISTORY_DB"]).recent(50))
