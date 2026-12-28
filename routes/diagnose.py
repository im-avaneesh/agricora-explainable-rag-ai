import logging
import os
import uuid

from flask import Blueprint, current_app, flash, redirect, render_template, request

from services import labels
from services.advice.engine import get_engine
from services.history import UNCERTAIN, History
from services.vision import gradcam, quality
from services.vision.predictor import get_predictor

diagnose_bp = Blueprint("diagnose", __name__)
log = logging.getLogger(__name__)


def _extension(filename):
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


@diagnose_bp.route("/diagnose", methods=["GET", "POST"])
def diagnose():
    if request.method == "GET":
        return render_template("diagnose.html")
    config = current_app.config
    upload = request.files.get("image")
    if not upload or not upload.filename:
        flash("Choose an image first.", "danger")
        return redirect(request.url)
    extension = _extension(upload.filename)
    if extension not in config["ALLOWED_EXTENSIONS"]:
        flash("Use a PNG or JPG image.", "warning")
        return redirect(request.url)

    try:
        predictor = get_predictor(config["MODEL_DIR"])
    except FileNotFoundError as error:
        log.error("%s", error)
        flash("The trained model is not installed. See the README.", "danger")
        return redirect(request.url)

    name = f"{uuid.uuid4().hex}.{extension}"
    path = os.path.join(config["UPLOAD_FOLDER"], name)
    upload.save(path)
    try:
        pixels = predictor.load_image(path)
    except ValueError:
        os.remove(path)
        flash("That file could not be read as an image.", "danger")
        return redirect(request.url)

    prediction = predictor.predict(path)
    image_quality = quality.assess(pixels)
    history = History(config["HISTORY_DB"])
    guesses = [{"name": f"{labels.crop_name(p['crop'])}: {labels.disease_name(p['disease'])}",
                "confidence": p["confidence"]} for p in prediction["top_3"]]
    if prediction["uncertain"]:
        # No crop, disease or treatment is claimed below the threshold.
        history.record("Unknown", UNCERTAIN, prediction["confidence"], name)
        return render_template("uncertain.html", image=name, guesses=guesses, image_quality=image_quality)

    heatmap = gradcam.save_overlay(predictor, path, prediction["index"], config["HEATMAP_FOLDER"])
    healthy = labels.is_healthy(prediction["disease"])
    advice = None
    if not healthy:
        try:
            advice = get_engine(config, history).advise(prediction["crop"], prediction["disease"])
        except FileNotFoundError as error:
            log.warning("%s", error)
    history.record(labels.crop_name(prediction["crop"]), labels.disease_name(prediction["disease"]),
                   prediction["confidence"], name, advice)
    return render_template("result.html", image=name, heatmap=heatmap, healthy=healthy, advice=advice,
                           crop=labels.crop_name(prediction["crop"]),
                           disease=labels.disease_name(prediction["disease"]),
                           confidence=prediction["confidence"], guesses=guesses, image_quality=image_quality)
