import pytest

from services import labels
from services.advice.checks import amounts, check_claim, check_sections
from services.advice.chunking import MAX_WORDS, chunk_page, is_bibliography
from services.advice.engine import AdviceEngine
from services.advice.llm import make_provider
from services.advice.retriever import BM25, Retriever

GOOD = {"summary": [{"text": "Early blight causes dark spots with rings.", "citations": [1], "quote": ""}]}


class FakeRetriever:
    embedder = None

    def __init__(self, evidence):
        self.evidence = evidence

    def search(self, *args, **kwargs):
        return self.evidence


class FakeProvider:
    name = "Fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate(self, prompt):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def engine(evidence, history, monkeypatch):
    monkeypatch.setattr("services.advice.checks.sentence_similarity", lambda _embedder: None)
    return lambda reply: AdviceEngine(FakeRetriever(evidence), FakeProvider(reply) if reply else None, history)


# --- claims

def test_claim_without_a_valid_citation_is_removed(evidence):
    for citations in ([], [9], [0], ["1"], None, 1, "1", [[1]], [True]):
        assert check_claim({"text": "Remove debris.", "citations": citations}, evidence)[1] == "no valid citation"


def test_dose_needs_an_exact_quote(evidence):
    claim = {"text": "Spray mancozeb at 2 g/l.", "citations": [1]}
    assert check_claim(claim, evidence)[1] == "amount without an exact quote"
    assert check_claim({**claim, "quote": "mancozeb at 3 g/l"}, evidence)[1] == "amount without an exact quote"
    assert check_claim({**claim, "quote": "Apply mancozeb at 2 g/l"}, evidence)[0]["quote"] == "Apply mancozeb at 2 g/l"


def test_dose_that_differs_from_its_quote_is_removed(evidence):
    claim = {"text": "Spray mancozeb at 20 g/l.", "citations": [1], "quote": "Apply mancozeb at 2 g/l"}
    assert check_claim(claim, evidence)[1] == "amount differs from the quote"


def test_quote_must_come_from_the_cited_passage(evidence):
    claim = {"text": "Spray mancozeb at 2 g/l.", "citations": [2], "quote": "Apply mancozeb at 2 g/l"}
    assert check_claim(claim, evidence)[0] is None


def test_amounts_reads_ranges_and_units():
    assert amounts("every 7 to 10 days") == {("7", "day"), ("10", "day")}
    assert amounts("1.5-2 lb/acre or 0.2%") == {("1.5", "lb"), ("2", "lb"), ("0.2", "%")}
    assert amounts("found in 2 regions") == set()
    assert amounts("every two weeks") == {("2", "week")} == amounts("every 2 weeks")


def test_unrelated_claim_is_removed(evidence):
    kept, removed = check_sections(GOOD, evidence, similarity=lambda claim, passage: 0.1)
    assert not kept["summary"] and removed[0]["reason"] == "not similar to the cited passage"


def test_malformed_model_output_does_not_crash(evidence):
    for raw in (None, [], "text", {"summary": "text"}, {"summary": ["text", 3, None]}):
        kept, _ = check_sections(raw, evidence)
        assert not any(kept.values())


# --- engine

def test_advice_is_cached(engine):
    subject = engine(GOOD)
    assert subject.advise("tomato", "early blight")["cached"] is False
    assert subject.advise("tomato", "early blight")["cached"] is True
    assert subject.provider.calls == 1


def test_provider_failure_is_reported_and_not_cached(engine):
    subject = engine(RuntimeError("offline"))
    for _ in range(2):
        result = subject.advise("tomato", "early blight")
        assert result["status"] == "provider_error" and result["sections"] == {}
    assert subject.provider.calls == 2


def test_no_provider_gives_sources_but_no_advice(engine):
    result = engine(None).advise("tomato", "early blight")
    assert result["status"] == "no_provider" and result["sections"] == {} and len(result["evidence"]) == 2


def test_no_sources_skips_the_provider(history):
    provider = FakeProvider(GOOD)
    result = AdviceEngine(FakeRetriever([]), provider, history).advise("tomato", "early blight")
    assert result["status"] == "no_sources" and provider.calls == 0


def test_there_is_no_fake_provider_to_fall_back_to():
    assert make_provider({"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": ""}) is None
    assert make_provider({"LLM_PROVIDER": "none", "GEMINI_API_KEY": "x"}) is None


# --- text

def test_chunks_fit_the_embedding_model_and_lose_nothing():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_page(" ".join(words))
    assert all(len(c.split()) <= MAX_WORDS for c in chunks)
    assert {w for c in chunks for w in c.split()} == set(words)


def test_bibliography_is_detected():
    text = "Sato H. J. Phytopathol. 2008;156:1-7. Lee et al. 2010 doi 10.1. Khan 2012;3:4-9. Roy et al. 2015 Journal 7-9."
    assert is_bibliography(text) and not is_bibliography("Remove infected leaves and rotate crops in 2020.")


def test_bm25_prefers_the_matching_text():
    scores = BM25(["apple scab on leaves", "tomato late blight", "late frost"]).scores("late blight")
    assert max(scores, key=scores.get) == 1


def test_labels():
    assert labels.crop_key("cherry (including sour)") == "cherry" and labels.crop_key("pepper, bell") == "pepper"
    assert "green mite" in labels.search_queries("Cassava", "Green Mottle (CGM)")[0]


@pytest.mark.parametrize("disease,text,expected", [
    ("early blight", "Late blight is caused by Phytophthora infestans.", False),
    ("early blight", "Early blight is caused by Alternaria solani.", True),
    ("esca (black measles)", "Prune vines and escape frost damage.", False),
    ("target spot", "Brown target spots followed by blighting.", False),
    ("BrownSpot", "Brown leaf spot of rice", True),
])
def test_passage_must_name_the_disease(disease, text, expected):
    assert labels.names_disease(disease, text) is expected


def test_every_disease_class_matches_its_own_search_query():
    from ml.data import class_names
    for label in class_names():
        crop, disease = label.split("___")
        if not labels.is_healthy(disease):
            assert all(labels.names_disease(disease, q) for q in labels.search_queries(crop, disease)), label


def test_engine_passes_the_disease_rule_to_retrieval(evidence, history):
    class Recorder(FakeRetriever):
        def search(self, *args, accept=None, **kwargs):
            return [e for e in self.evidence if accept(e["text"])]
    result = AdviceEngine(Recorder(evidence), None, history).advise("tomato", "early blight")
    assert [e["title"] for e in result["evidence"]] == ["Guide A"]


def test_missing_or_empty_index_is_explained(tmp_path):
    for folder in (tmp_path, tmp_path / "absent"):
        with pytest.raises(FileNotFoundError, match="build_index"):
            Retriever(str(folder))
