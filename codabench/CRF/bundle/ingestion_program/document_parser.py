"""Check the documents returned by the participant's model.py and extract their CRF.

A returned document has the format of the CLEF eHealth 2027 datasets:

    {"id": ..., "text": ..., "crf": {<group>: [{"item", "value", "supporting_text"}]}}

`id` and `supporting_text` are optional: the document is identified by its key in the returned
dict, and the supporting text is only evaluated in French.
"""

from numbers import Real


def parse_document(document_name, document, input_text):
    """Return the document's CRF, in the format the scoring program expects.

    Raises ValueError, with a message for the participant, when the document is invalid."""
    if not isinstance(document, dict):
        raise ValueError(f"expected a dict, got {type(document).__name__}")

    if document.get("id") is not None and str(document["id"]) != document_name:
        raise ValueError(f"'id' is '{document['id']}', it must be the document name")

    if "text" not in document:
        raise ValueError("'text' is missing")
    if document["text"] != input_text:
        raise ValueError("'text' doesn't match the document's input text")

    if not isinstance(document.get("crf"), dict):
        raise ValueError("'crf' must be a dict of group name to list of items")

    crf = {}
    for group, entries in document["crf"].items():
        if not isinstance(entries, list):
            raise ValueError(f"group '{group}': expected a list of items, got {type(entries).__name__}")
        crf[group] = [parse_entry(f"group '{group}', entry {i}", entry) for i, entry in enumerate(entries)]
    return crf


def parse_entry(label, entry):
    if not isinstance(entry, dict):
        raise ValueError(f"{label}: expected a dict, got {type(entry).__name__}")

    item = entry.get("item")
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"{label}: 'item' must be the name of the item, got {item!r}")

    # A number can be given as such. An empty value means that the item is not filled.
    value = entry.get("value")
    if value is None:
        value = ""
    elif isinstance(value, Real) and not isinstance(value, bool):
        value = str(value)
    elif not isinstance(value, str):
        raise ValueError(f"{label} ('{item}'): 'value' must be a string or a number, got {value!r}")

    supporting_text = entry.get("supporting_text") or ""
    if not isinstance(supporting_text, str):
        raise ValueError(f"{label} ('{item}'): 'supporting_text' must be a string, got {supporting_text!r}")

    return {"item": item.strip(), "value": value.strip(), "supporting_text": supporting_text}
