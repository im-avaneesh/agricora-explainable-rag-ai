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

# A passage must match its disease's pattern to be used as evidence. Without this
# rule, late blight pages were returned for early blight, and unrelated grape
# pages for esca. Diseases not listed here use their own name.
_NAMES = {
    "Bacterial Blight (CBB)": r"bacterial blight|\bCBB\b",
    "Brown Streak Disease (CBSD)": r"brown streak|\bCBSD\b",
    "Green Mottle (CGM)": r"green (spider )?mites?\b|mononychellus|\bCGM\b",
    "Mosaic Disease (CMD)": r"cassava mosaic|mosaic disease|\bCMD\b",
    "BrownSpot": r"brown (leaf )?spots?\b|bipolaris",
    "Hispa": r"\bhispa\b",
    "LeafBlast": r"\bblast\b|pyricularia|magnaporthe",
    "apple scab": r"\bscab\b|venturia",
    "black rot": r"black rot|botryosphaeria|guignardia|frogeye",
    "cedar apple rust": r"cedar[ -]apple|gymnosporangium",
    "powdery mildew": r"powdery mildew|podosphaera",
    "cercospora leaf spot gray leaf spot": r"gr[ae]y leaf spot|cercospora",
    "common rust": r"common (leaf )?rust|puccinia sorghi",
    "northern leaf blight": r"(northern|turcicum) (corn )?leaf blight|turcicum",
    "esca (black measles)": r"\besca\b|black measles",
    "leaf blight (isariopsis leaf spot)": r"isariopsis|pseudocercospora",
    "haunglongbing (citrus greening)": r"huanglongbing|\bHLB\b|citrus greening",
    "bacterial spot": r"bacterial (leaf )?spot|xanthomonas",
    "early blight": r"early blight|alternaria solani",
    "late blight": r"late blight|phytophthora infestans",
    "leaf mold": r"leaf mou?ld|passalora|cladosporium|fulvia",
    "septoria leaf spot": r"septoria",
    "spider mites two-spotted spider mite": r"spider mites?\b|tetranychus",
    "target spot": r"target spot\b|corynespora|corynospora",
    "tomato mosaic virus": r"tomato mosaic|tobacco mosaic|\bToMV\b|tobamovirus",
    "tomato yellow leaf curl virus": r"yellow leaf curl|\bTYLCV?\b",
}


def names_disease(disease, text):
    pattern = _NAMES.get(disease, re.escape(disease))
    return re.search(pattern, text, re.IGNORECASE) is not None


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


def search_queries(crop, disease):
    """One query for symptoms and one for treatment, so neither crowds out the other."""
    name, crop = _SEARCH.get(disease, disease), crop_key(crop)
    return [f"{name} symptoms and causes in {crop}", f"{name} control and management in {crop}"]
