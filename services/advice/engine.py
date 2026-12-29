"""Retrieve passages, generate cited advice, check it, and cache it."""
import hashlib
import itertools
import json
import logging
import threading

from services import labels
from services.advice import checks, llm
from services.advice.retriever import Retriever, timed

log = logging.getLogger(__name__)
MIN_SCORE = 0.05    # drops clear mismatches only. It cannot detect a missing disease, see find_evidence.
POOL = 40
PASSAGES = 6


def find_evidence(retriever, crop, disease):
    """Best passages for symptoms and for treatment, taken in turn.

    Each passage must name the disease. Re-ranker scores alone cannot tell that a
    disease is missing: they gave unrelated grape passages 0.87 for a disease the library lacks.
    """
    lists = [retriever.search(query, crop=labels.crop_key(crop), k=PASSAGES, pool=POOL, min_score=MIN_SCORE,
                              accept=lambda text: labels.names_disease(disease, text))
             for query in labels.search_queries(crop, disease)]
    merged = {}
    for pair in itertools.zip_longest(*lists):
        for chunk in filter(None, pair):
            merged.setdefault((chunk["title"], chunk["page"], chunk["text"]), chunk)
    return list(merged.values())[:PASSAGES]


class AdviceEngine:
    """status is one of:
    ok              checked advice is available
    no_sources      nothing relevant in the library
    no_provider     no language model is configured
    provider_error  the language model call failed (never cached)
    nothing_passed  every generated claim failed its check
    """

    def __init__(self, retriever, provider, history):
        self.retriever, self.provider, self.history = retriever, provider, history

    def advise(self, crop, disease):
        found, retrieval_ms = timed(find_evidence, self.retriever, crop, disease)
        evidence = [{k: c[k] for k in ("title", "publisher", "year", "page", "source_url", "text", "score")} for c in found]
        result = {
            "status": "ok", "sections": {}, "evidence": evidence, "removed": [], "cached": False,
            "meta": {"provider": self.provider.name if self.provider else "None", "retrieval_ms": retrieval_ms,
                     "llm_ms": 0, "publishers": sorted({e["publisher"] for e in evidence})}}
        if not evidence:
            return {**result, "status": "no_sources"}
        if not self.provider:
            return {**result, "status": "no_provider"}

        prompt = llm.build_prompt(labels.crop_name(crop), labels.disease_name(disease), evidence)
        key = hashlib.sha256(json.dumps([llm.PROMPT_VERSION, self.provider.name, prompt]).encode()).hexdigest()
        cached = self.history.get_cached(key)
        if cached:
            cached["cached"] = True
            cached["meta"].update(retrieval_ms=retrieval_ms, llm_ms=0)
            return cached
        try:
            raw, result["meta"]["llm_ms"] = timed(self.provider.generate, prompt)
        except Exception as error:
            # The message can contain request details, so log only its type and code.
            log.warning("Advice generation failed: %s %s", type(error).__name__, getattr(error, "code", ""))
            return {**result, "status": "provider_error"}
        similarity = checks.sentence_similarity(self.retriever.embedder)
        result["sections"], result["removed"] = checks.check_sections(raw, evidence, similarity)
        if not any(result["sections"].values()):
            return {**result, "status": "nothing_passed"}
        self.history.set_cached(key, crop, disease, llm.PROMPT_VERSION, result)
        return result


_engines = {}
_lock = threading.Lock()


def get_engine(config, history):
    """Create the engine on first use, so the app starts without loading any model."""
    key = (config["INDEX_DIR"], config["LLM_PROVIDER"], history.path)
    with _lock:
        if key not in _engines:
            _engines[key] = AdviceEngine(Retriever(config["INDEX_DIR"]), llm.make_provider(config), history)
        return _engines[key]
