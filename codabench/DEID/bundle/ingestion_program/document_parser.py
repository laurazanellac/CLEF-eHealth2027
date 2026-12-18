"""Check the documents returned by the participant's model.py and extract their spans.

A returned document has the format of the CLEF eHealth 2027 datasets:

    {"id": ..., "text": ..., "spans": [{"pii_type_category", "pii_type_detail", "begin", "end", "text"}]}

`id`, `pii_type_detail` and the spans' `text` are optional: the document is identified by its
key in the returned dict, and a span's text is always read from its offsets.
"""

from numbers import Integral


def parse_document(document_name, document, input_text):
    """Return the document's spans, in the format the scoring program expects.

    Raises ValueError, with a message for the participant, when the document is invalid."""
    if not isinstance(document, dict):
        raise ValueError(f"expected a dict, got {type(document).__name__}")

    if document.get("id") is not None and str(document["id"]) != document_name:
        raise ValueError(f"'id' is '{document['id']}', it must be the document name")

    if "text" not in document:
        raise ValueError("'text' is missing")
    if document["text"] != input_text:
        raise ValueError("'text' doesn't match the document's input text")

    if not isinstance(document.get("spans"), list):
        raise ValueError("'spans' must be a list, empty if the document has no PII")

    spans = []
    for index, span in enumerate(document["spans"]):
        if not isinstance(span, dict):
            raise ValueError(f"span {index}: expected a dict, got {type(span).__name__}")

        begin, end = span.get("begin"), span.get("end")
        for field, value in (("begin", begin), ("end", end)):
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise ValueError(f"span {index}: '{field}' must be an integer, got {value!r}")
        begin, end = int(begin), int(end)
        if not 0 <= begin < end <= len(input_text):
            raise ValueError(
                f"span {index}: invalid offsets [{begin}, {end}] (the text has {len(input_text)} characters)"
            )

        # A span with no category can't be scored, so it is dropped instead of
        # failing the whole run.
        if not span.get("pii_type_category"):
            print(f"WARNING: {document_name}: span {index} has no pii_type_category, dropping.")
            continue

        text = input_text[begin:end]
        if span.get("text") is not None and span["text"] != text:
            print(
                f"WARNING: {document_name}: the text of span {index} differs from "
                f"text[{begin}:{end}]. The offsets are used."
            )

        spans.append(
            {
                "pii_type_category": span["pii_type_category"],
                "pii_type_detail": span.get("pii_type_detail") or "",
                "begin": begin,
                "end": end,
                "text": text,
            }
        )

    return spans
