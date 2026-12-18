import os
import random
import re

from datasets import load_dataset

# Test kit for the organizers: returns the reference annotations of the development set, with
# errors in some documents so that the error tables of the report are filled. With
# ERROR_RATE = 0, every score must be 1. The same file can be submitted to every language.
LANGUAGE = os.environ["CLEF_LANGUAGE"]
DATASETS = {
    "fr": "CLEF-eHealth/PARHAF-de_identification-FR",
    "it": "CLEF-eHealth/eCREAM-de_identification-IT",
    "en": "CLEF-eHealth/eCREAM-de_identification-EN",
    "de": "CLEF-eHealth/GraSCCo-de_identification-DE",
}
ERROR_RATE = 0.3  # share of the documents that get errors
SPAN_ERROR_RATE = 0.3  # in those documents, share of the spans that are changed


class Model:
    SEEDS = [None]
    SYSTEM_NAME = "GoldKit"
    SYSTEM_DESCRIPTION = f"Reference annotations of the development set, errors in {ERROR_RATE:.0%} of the documents"

    def __init__(self):
        dev = load_dataset(DATASETS[LANGUAGE], split="dev")
        self.gold = {str(document["id"]): document for document in dev}
        # (category, detailed type) pairs of the development set
        self.pairs = sorted({
            (span["pii_type_category"], span["pii_type_detail"]) for document in dev for span in document["spans"]
        })

    def set_seed(self, seed):
        self.random = random.Random(seed)

    def add_errors(self, text, spans):
        """Missed spans, wrong categories and detailed types, shorter spans, and one false positive"""
        changed = []
        for span in spans:
            error = self.random.random()
            if error < SPAN_ERROR_RATE / 4:
                continue  # missed
            span = dict(span)
            if error < SPAN_ERROR_RATE / 2:
                span["pii_type_category"], span["pii_type_detail"] = self.random.choice(self.pairs)
            elif error < 3 * SPAN_ERROR_RATE / 4:
                same_category = [d for c, d in self.pairs if c == span["pii_type_category"]]
                span["pii_type_detail"] = self.random.choice(same_category)
            elif error < SPAN_ERROR_RATE and span["end"] - span["begin"] > 2:
                span["end"] -= (span["end"] - span["begin"]) // 2
                span["text"] = text[span["begin"]:span["end"]]
            changed.append(span)
        # A word outside the spans, with a random category
        taken = set(index for span in spans for index in range(span["begin"], span["end"]))
        for match in re.finditer(r"\w{4,}", text):
            if not taken.intersection(range(match.start(), match.end())):
                category, detail = self.random.choice(self.pairs)
                changed.append({
                    "pii_type_category": category, "pii_type_detail": detail,
                    "begin": match.start(), "end": match.end(), "text": match.group(),
                })
                break
        return changed

    def predict(self, document_names, texts):
        documents = {}
        for name, text in zip(document_names, texts):
            spans = self.gold[name]["spans"]
            if self.random.random() < ERROR_RATE:
                spans = self.add_errors(text, spans)
            documents[name] = {"id": name, "text": text, "spans": spans}
        return documents
