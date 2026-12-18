"""CRF of each language of the task: its items and their valid values.

The items and values are the ones of the CLEF eHealth 2027 datasets.

- "no_information": the value of an item the document says nothing about. None in French,
  where every document has an answer ("NonApplicable" is one of the six classes).
- "items": for each item, the list of its valid values. "number" says whether any number is
  valid too.
- "justification": whether the passage supporting the value is annotated (`supporting_text`).
"""

YES_NO = {"values": ["yes", "no"], "number": False}

ECREAM_ITEMS = {
    "Body temperature": {"values": ["hyperthermic", "normothermic", "hypothermic"], "number": True},
    "Heart Rate": {"values": ["bradicardic", "normocardic", "tachycardic"], "number": True},
    "Respiratory Rate": {"values": ["bradypnoic", "eupnoic", "tachypnoic"], "number": True},
    "Level of autonomy (mobility)": {
        "values": [
            "walking independently",
            "walking with auxiliary aids",
            "walking with physical assistance",
            "bedridden",
        ],
        "number": False,
    },
    "Level of consciousness (GCS+AVPU)": {"values": ["A", "V", "P", "U"], "number": True},
    "History of drug allergy": YES_NO,
    "Antihypertensive therapy": YES_NO,
    "SpO2 in AA": {"values": ["positive", "negative"], "number": True},
    "Brain CT scan, any abnormality": YES_NO,
}

# Other spellings of a value, in lower case
SYNONYMS = {"y": "yes", "n": "no"}

RESPONSE_ITEM = "response to treatment"

SCHEMAS = {
    "fr": {
        "name": "French",
        "no_information": None,
        "justification": True,
        "items": {
            RESPONSE_ITEM: {
                "values": [
                    "ReponseComplete",
                    "ReponsePartielle",
                    "MaladieStable",
                    "MaladieProgressive",
                    "NonDetermine",
                    "NonApplicable",
                ],
                "number": False,
            },
        },
    },
    "de": {
        "name": "German",
        "no_information": "not available",
        "justification": False,
        "items": {
            item: YES_NO
            for item in (
                "headache",
                "vertigo or dizziness",
                "syncope",
                "stroke",
                "transient ischemic attack",
                "atrial fibrillation",
                "hypertension",
                "diabetes mellitus",
                "dyslipidemia",
                "multiple sclerosis",
                "infection",
                "cranial MRI",
                "cranial CT",
                "neurovascular ultrasound",
                "lumbar puncture / CSF",
                "ECG",
                "echocardiography",
                "nerve conduction / EMG",
                "EEG",
            )
        },
    },
    "it": {
        "name": "Italian",
        "no_information": "unknown",
        "justification": False,
        "items": ECREAM_ITEMS,
    },
    "en": {
        "name": "English",
        "no_information": "unknown",
        "justification": False,
        "items": ECREAM_ITEMS,
    },
}

_language = None


def set_language(language):
    """Choose the schema every function below reads."""
    global _language
    if language not in SCHEMAS:
        raise ValueError(f"Unknown language '{language}'. Expected one of {sorted(SCHEMAS)}")
    _language = language


def get_schema():
    if _language is None:
        raise RuntimeError("set_language() must be called first")
    return SCHEMAS[_language]


def get_language_name():
    return get_schema()["name"]


def get_items():
    """Names of the items, in the order of the report"""
    return list(get_schema()["items"])


def has_justification():
    """True when the language has justification passages to evaluate"""
    return get_schema()["justification"]


def get_valid_labels():
    """Return the set of valid response-to-treatment (RECIST) classes"""
    return set(SCHEMAS["fr"]["items"][RESPONSE_ITEM]["values"])


def to_number(value):
    """The number a value is, None if it is not one. "36,5" and "36.50" are both 36.5."""
    text = value.strip().replace(",", ".")
    digits = text[1:] if text.startswith("-") else text
    if digits.count(".") <= 1 and digits.replace(".", "", 1).isdigit() and digits.isascii():
        return float(text)
    return None


def normalize_value(item, value):
    """Value to compare, for an item of the German, Italian and English CRF.

    None: no information. A float: a number. Otherwise the valid value itself, whatever the
    case it is written in, or the text as it is when it is not a valid value."""
    schema = get_schema()
    text = " ".join(value.split())
    if not text or text.lower() == schema["no_information"]:
        return None

    number = to_number(text)
    if number is not None and schema["items"][item]["number"]:
        return number

    lowered = SYNONYMS.get(text.lower(), text.lower())
    for valid in schema["items"][item]["values"]:
        if lowered == valid.lower():
            return valid
    return text


def is_valid_value(item, value):
    """True when the value is one the CRF allows for this item"""
    schema = get_schema()
    if schema["no_information"] is None:
        return value in schema["items"][item]["values"]
    normalized = normalize_value(item, value)
    return (
        normalized is None
        or isinstance(normalized, float)
        or normalized in schema["items"][item]["values"]
    )
