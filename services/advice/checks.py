"""Check generated claims against the passages they cite. A claim that fails is not shown."""
import re

_UNIT = (r"(?:%|percent|ppm|(?:fl\.?\s*)?oz|ounces?|lbs?|pounds?|mg|kg|g|grams?|ml|litres?|liters?|l|pints?|pt|"
         r"quarts?|qt|gal(?:lons?)?|cc|tsp|tbsp|teaspoons?|tablespoons?|hours?|hrs?|days?|weeks?)\b|%")
_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
_NUMBER = r"(?:\d+(?:[.,/]\d+)*|\b(?:" + "|".join(_WORDS) + r")\b)"
_AMOUNT = re.compile(rf"({_NUMBER})(?:\s*(?:-|–|—|to|and|or)\s*({_NUMBER}))?\s*({_UNIT})", re.I)
_ALIASES = {"percent": "%", "ounce": "oz", "pound": "lb", "gram": "g", "litre": "l", "liter": "l", "pint": "pt",
            "quart": "qt", "gallon": "gal", "teaspoon": "tsp", "tablespoon": "tbsp", "hr": "hour"}
_SECTIONS = ("summary", "symptoms", "causes", "organic", "chemical", "ipm", "prevention")
MIN_SIMILARITY = 0.45


def normalise(text):
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    return " ".join(text.split())


def amounts(text):
    """{(number, unit)} for every dose, rate or interval. '2-3 g/l' gives ('2','g') and ('3','g')."""
    found = set()
    for first, second, unit in _AMOUNT.findall(text):
        unit = re.sub(r"fl\.?\s*", "", unit.lower())
        unit = unit if len(unit) <= 2 else unit.rstrip("s")
        unit = "lb" if unit == "lbs" else unit
        for number in filter(None, (first, second)):
            number = number.lower()
            number = str(_WORDS.index(number) + 1) if number in _WORDS else number
            found.add((number, _ALIASES.get(unit, unit)))
    return found


def check_claim(claim, evidence, similarity=None):
    """Return (clean claim, None) or (None, reason)."""
    if not isinstance(claim, dict) or not str(claim.get("text", "")).strip():
        return None, "malformed"
    text = " ".join(re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", str(claim["text"])).split())
    cited = claim.get("citations")
    cited = [c for c in cited if type(c) is int and 1 <= c <= len(evidence)] if isinstance(cited, list) else []
    cited = list(dict.fromkeys(cited))
    if not cited:
        return None, "no valid citation"
    passages = [evidence[c - 1]["text"] for c in cited]
    quote = " ".join(str(claim.get("quote") or "").split()).strip("\"' ")
    needed = amounts(text)
    if needed:
        if not quote or not any(normalise(quote) in normalise(p) for p in passages):
            return None, "amount without an exact quote"
        if not needed <= amounts(quote):
            return None, "amount differs from the quote"
    if similarity and max(similarity(text, p) for p in passages) < MIN_SIMILARITY:
        return None, "not similar to the cited passage"
    return {"text": text, "citations": cited, "quote": quote if needed else ""}, None


def check_sections(raw, evidence, similarity=None):
    """Return ({section: [claims]}, [removed claims with reasons])."""
    kept, removed = {}, []
    for name in _SECTIONS:
        kept[name] = []
        claims = raw.get(name) if isinstance(raw, dict) else None
        for claim in claims if isinstance(claims, list) else []:
            clean, reason = check_claim(claim, evidence, similarity)
            if clean:
                kept[name].append(clean)
            else:
                removed.append({"section": name, "reason": reason,
                                "text": str(claim.get("text", "") if isinstance(claim, dict) else claim)[:300]})
    return kept, removed


def sentence_similarity(embedder):
    """Cosine similarity between a claim and the closest part of a passage.

    This catches claims about something else entirely. It does not prove that the
    passage supports the claim: "use X" and "do not use X" look alike to it.
    """
    cache = {}

    def similarity(claim, passage):
        if passage not in cache:
            sentences = [s for s in re.split(r"(?<=[.;:])\s+", passage) if len(s.split()) >= 4] or [passage]
            windows = sentences + [" ".join(pair) for pair in zip(sentences, sentences[1:])]
            cache[passage] = embedder.encode(windows, normalize_embeddings=True)
        return float((cache[passage] @ embedder.encode(claim, normalize_embeddings=True)).max())
    return similarity
