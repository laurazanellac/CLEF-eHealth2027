"""Label schema of each language of the task.

The categories (`pii_type_category`) and detailed types (`pii_type_detail`) are the ones of
the CLEF eHealth 2027 datasets. They differ from one language to another, the metrics do not.

- "categories": the categories evaluated. Any other one is ignored, with a warning.
- "detail_groups": the detailed types evaluated, by group. A category that is in no group has
  no detailed type to evaluate: either it has none, or its only one repeats the category.
"""

SCHEMAS = {
    "fr": {
        "name": "French",
        "categories": {
            "ADDRESS",
            "CITY",
            "COUNTRY",
            "EMAIL_ADDRESS",
            "FAMILY_STATUS",
            "FIRST_NAME",
            "IDENTIFYING_CODE",
            "IDENTIFYING_DATE",
            "LAST_NAME",
            "PATIENT_BIRTHDATE",
            "PATIENT_NATIONALITY",
            "PATIENT_SOCIAL_IDENTITY",
            "PHONE_NUMBER",
            "UNIDENTIFYING_DATE",
            "URL",
            "ZIPCODE",
        },
        # In French, the detailed type is the role of the person or place mentioned.
        "detail_groups": {
            "RolePER": {
                "categories": {"FIRST_NAME", "LAST_NAME"},
                "values": {"PATIENT", "CARER", "OTHER"},
            },
            "RoleLOC": {
                "categories": {"ADDRESS", "CITY", "COUNTRY", "ZIPCODE"},
                "values": {"PATIENT", "HOSPITAL", "OTHER"},
            },
            "RoleNUM": {
                "categories": {"PHONE_NUMBER", "EMAIL_ADDRESS"},
                "values": {"PATIENT", "HOSPITAL", "CARER", "OTHER"},
            },
            "CodeType": {
                "categories": {"IDENTIFYING_CODE"},
                "values": {"IEP", "INS", "NIA", "NIPOUIPP", "NIR", "NSS", "OTHER"},
            },
        },
    },
    "de": {
        "name": "German",
        "categories": {"AGE", "CONTACT", "DATE", "ID", "LOCATION", "NAME", "PROFESSION"},
        # Detailed types listed in the GraSCCo data card.
        "detail_groups": {
            "NAME": {
                "categories": {"NAME"},
                "values": {
                    "NAME_DOCTOR",
                    "NAME_EXT",
                    "NAME_PATIENT",
                    "NAME_RELATIVE",
                    "NAME_TITLE",
                    "NAME_USERNAME",
                },
            },
            "LOCATION": {
                "categories": {"LOCATION"},
                "values": {
                    "LOCATION_CITY",
                    "LOCATION_COUNTRY",
                    "LOCATION_HOSPITAL",
                    "LOCATION_ORGANIZATION",
                    "LOCATION_STREET",
                    "LOCATION_ZIP",
                },
            },
            "CONTACT": {
                "categories": {"CONTACT"},
                "values": {"CONTACT_EMAIL", "CONTACT_FAX", "CONTACT_PHONE"},
            },
            "DATE": {
                "categories": {"DATE"},
                "values": {"DATE", "DATE_BIRTH"},
            },
        },
    },
    "it": {
        "name": "Italian",
        "categories": {
            "DATA",
            "LUOGO",
            "MAIL",
            "NOME_PERSONA",
            "NUM_TELEFONO",
            "ORGANIZZAZIONE",
            "PARENTE",
        },
        "detail_groups": {},
    },
    "en": {
        "name": "English",
        "categories": {
            "DATE",
            "EMAIL_ADDRESS",
            "FAMILY_MEMBER",
            "HEALTHCARE_ORGANISATION",
            "LOCATION",
            "NAME",
            "PHONE_NUMBER",
        },
        "detail_groups": {},
    },
}

_language = None


def set_language(language):
    """Choose the schema every function below reads."""
    global _language
    if language not in SCHEMAS:
        raise ValueError(f"Unknown language '{language}'. Expected one of {sorted(SCHEMAS)}")
    _language = language


def _schema():
    if _language is None:
        raise RuntimeError("set_language() must be called first")
    return SCHEMAS[_language]


def get_language_name():
    return _schema()["name"]


def get_valid_labels():
    """Return the set of valid entity categories"""
    return set(_schema()["categories"])


def get_role_entity_mapping():
    """Return {detail group: categories it applies to}"""
    return {group: set(g["categories"]) for group, g in _schema()["detail_groups"].items()}


def get_valid_role_values():
    """Return {detail group: valid detailed types}"""
    return {group: set(g["values"]) for group, g in _schema()["detail_groups"].items()}


def get_role_group(label):
    """Return the detail group of a category, None when its detailed type is not evaluated"""
    for group, categories in get_role_entity_mapping().items():
        if label in categories:
            return group
    return None
