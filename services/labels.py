"""Readable names for dataset labels such as 'corn (maize)___common rust'."""
import re

_DISEASES = {
    "BrownSpot": "Brown spot", "LeafBlast": "Leaf blast", "Hispa": "Hispa",
    "cercospora leaf spot gray leaf spot": "Gray leaf spot (Cercospora)",
    "spider mites two-spotted spider mite": "Two-spotted spider mite",
    "tomato mosaic virus": "Tomato mosaic virus",
    "tomato yellow leaf curl virus": "Tomato yellow leaf curl virus",
}
# Extra search words where the label alone finds the wrong or no documents.
# The cassava dataset's CGM class is cassava green mite damage. The unrelated
# "cassava green mottle" virus is only reported from Solomon Islands.
_SEARCH = {
    "Green Mottle (CGM)": "cassava green mite",
    "haunglongbing (citrus greening)": "huanglongbing HLB citrus greening psyllid",
    "Hispa": "rice hispa beetle",
    "BrownSpot": "brown spot Bipolaris oryzae",
    "LeafBlast": "leaf blast Magnaporthe Pyricularia",
    "esca (black measles)": "esca black measles trunk disease",
    "leaf blight (isariopsis leaf spot)": "leaf blight isariopsis leaf spot",
    "cercospora leaf spot gray leaf spot": "gray leaf spot cercospora",
    "spider mites two-spotted spider mite": "two-spotted spider mite",
}


def crop_key(crop):
    """'cherry (including sour)' -> 'cherry', 'pepper, bell' -> 'pepper'."""
    return re.split(r"[(,]", crop.lower())[0].strip()


def crop_name(crop):
    key = crop_key(crop)
    return {"pepper": "Bell pepper", "corn": "Corn (maize)"}.get(key, key.capitalize())


def disease_name(disease):
    return _DISEASES.get(disease, disease[:1].upper() + disease[1:])


def is_healthy(disease):
    return disease.lower() == "healthy"


def search_query(crop, disease):
    return f"{_SEARCH.get(disease, disease)} symptoms, management and control in {crop_key(crop)}"
