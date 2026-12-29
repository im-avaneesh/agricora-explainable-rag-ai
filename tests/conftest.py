import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SECRET_KEY", "test-only")

from services.history import History  # noqa: E402

EVIDENCE = [
    {"title": "Guide A", "publisher": "Extension A", "year": "2020", "page": 3, "source_url": "unknown", "score": 0.9,
     "text": "Early blight causes dark spots with rings on older leaves. Apply mancozeb at 2 g/l every 7 to 10 days."},
    {"title": "Guide B", "publisher": "Extension B", "year": "", "page": 8, "source_url": "https://example.org/b",
     "score": 0.8, "text": "Rotate crops for two years and remove infected plant debris after harvest."},
]


@pytest.fixture
def evidence():
    return [dict(e) for e in EVIDENCE]


@pytest.fixture
def history(tmp_path):
    return History(str(tmp_path / "history.db"))
