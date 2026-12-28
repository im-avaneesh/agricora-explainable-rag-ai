"""Split page text into chunks the embedding model can read in full.

all-MiniLM-L6-v2 truncates its input at 256 tokens. The old index used 400-word
chunks, so the end of every long chunk was never embedded and could not be found.
"""
import re

MAX_WORDS = 150
OVERLAP = 30
MIN_WORDS = 20


def clean(text):
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)   # re-join words hyphenated at line ends
    return " ".join(text.split())


def chunk_page(text):
    words = clean(text).split()
    if len(words) < MIN_WORDS:
        return []
    step = MAX_WORDS - OVERLAP
    starts = range(0, max(len(words) - OVERLAP, 1), step)
    return [" ".join(words[s:s + MAX_WORDS]) for s in starts]


def is_readable(text):
    """Reject tables of contents and pages in fonts that extract as garbage."""
    letters = sum(c.isascii() and c.isalpha() for c in text)
    return letters / max(len(text), 1) > 0.55


def is_bibliography(text):
    """Reference lists repeat the disease name but contain no guidance."""
    years = len(re.findall(r"\b(?:19|20)\d\d\b", text))
    markers = len(re.findall(r"\bdoi\b|et al\.|\b\d+\s*\(\d+\)\s*:|\bJ\.? |Journal|\d+[–-]\d+\.", text))
    return years >= 4 and markers >= 4
