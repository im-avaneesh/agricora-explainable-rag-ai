"""Web tests with a stub classifier, so they need no trained model, index or network."""
import io

import pytest
from PIL import Image

from app import create_app
from config import Config
from services.history import History
from services.vision.predictor import Predictor


class StubPredictor:
    uncertain, disease = False, "late blight"

    load_image = staticmethod(Predictor.load_image)

    def predict(self, _path):
        top = {"index": 0, "class_name": f"tomato___{self.disease}", "crop": "tomato", "disease": self.disease,
               "confidence": 0.9}
        return {**top, "top_3": [top], "uncertain": self.uncertain}


class StubEngine:
    def __init__(self, evidence, status="ok"):
        self.evidence, self.status = evidence, status

    def advise(self, _crop, _disease):
        claims = [{"text": "TREATMENT TEXT <b>", "citations": [1], "quote": ""}]
        return {"status": self.status, "sections": {"chemical": claims} if self.status == "ok" else {},
                "evidence": self.evidence, "removed": [], "cached": False,
                "meta": {"provider": "Stub", "retrieval_ms": 5, "llm_ms": 5, "publishers": ["Extension A"]}}


@pytest.fixture
def web(tmp_path, monkeypatch, evidence):
    app = create_app({"TESTING": True, "UPLOAD_FOLDER": str(tmp_path / "up"), "HEATMAP_FOLDER": str(tmp_path / "heat"),
                      "HISTORY_DB": str(tmp_path / "h.db")})
    predictor, engine = StubPredictor(), StubEngine(evidence)
    monkeypatch.setattr("routes.diagnose.get_predictor", lambda _dir: predictor)
    monkeypatch.setattr("routes.diagnose.get_engine", lambda _config, _history: engine)
    monkeypatch.setattr("routes.diagnose.gradcam.save_overlay", lambda *_: "heat.jpg")
    client = app.test_client()

    def send(data=None, name="leaf.png"):
        if data is None:
            buffer = io.BytesIO()
            Image.new("RGB", (300, 300), "green").save(buffer, "PNG")
            data = buffer.getvalue()
        return client.post("/diagnose", data={"image": (io.BytesIO(data), name)}, follow_redirects=True)
    client.send, client.predictor, client.engine = send, predictor, engine
    client.history = History(str(tmp_path / "h.db"))
    return client


@pytest.mark.parametrize("url", ["/", "/about", "/diagnose", "/history", "/dashboard"])
def test_pages_load(web, url):
    assert web.get(url).status_code == 200


def test_diagnosis_shows_advice_with_sources(web):
    page = web.send().get_data(as_text=True)
    assert "Late blight" in page and "Guide A" in page and 'href="#source-1"' in page
    assert "TREATMENT TEXT &lt;b&gt;" in page          # model output is escaped
    assert web.history.recent()[0]["disease"] == "Late blight"
    assert "Late blight" in web.get("/history").get_data(as_text=True)


def test_uncertain_result_shows_no_advice(web):
    web.predictor.uncertain = True
    page = web.send().get_data(as_text=True)
    assert "Please retake the photo" in page and "TREATMENT TEXT" not in page and "Guide A" not in page
    assert web.history.recent()[0]["disease"] == "Uncertain" and web.history.stats()["diseased"] == 0


def test_healthy_result_skips_advice(web):
    web.predictor.disease = "healthy"
    page = web.send().get_data(as_text=True)
    assert "No disease recognised" in page and "TREATMENT TEXT" not in page


@pytest.mark.parametrize("status,message", [("provider_error", "service failed"), ("no_provider", "No language model"),
                                            ("no_sources", "no relevant source"), ("nothing_passed", "failed its source checks")])
def test_missing_advice_is_explained(web, status, message):
    web.engine.status = status
    page = web.send().get_data(as_text=True)
    assert message in page and "TREATMENT TEXT" not in page


def test_bad_uploads_are_refused(web):
    assert "could not be read" in web.send(b"not an image").get_data(as_text=True)
    assert "PNG or JPG" in web.send(b"x", "leaf.exe").get_data(as_text=True)
    assert "Choose an image" in web.post("/diagnose", follow_redirects=True).get_data(as_text=True)
    assert web.history.stats()["total"] == 0


def test_missing_model_is_explained(web, monkeypatch):
    def missing(_dir):
        raise FileNotFoundError("no model")
    monkeypatch.setattr("routes.diagnose.get_predictor", missing)
    assert "model is not installed" in web.send().get_data(as_text=True)


def test_missing_index_still_gives_the_prediction(web, monkeypatch):
    def missing(_config, _history):
        raise FileNotFoundError("no index")
    monkeypatch.setattr("routes.diagnose.get_engine", missing)
    page = web.send().get_data(as_text=True)
    assert "Late blight" in page and "library is not installed" in page


def test_oversized_upload_and_unknown_page(web):
    assert "too large" in web.send(b"0" * (17 * 1024 * 1024)).get_data(as_text=True)
    assert web.get("/nowhere").status_code == 404


def test_secret_key_is_required():
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        create_app({"SECRET_KEY": None})


def test_defaults_are_safe():
    assert Config.HOST == "127.0.0.1" and Config.DEBUG is False
