import os
import random

from datasets import load_dataset

# Test kit for the organizers: returns the reference annotations of the development set, with
# errors in some documents so that the error tables of the report are filled. With
# ERROR_RATE = 0, every score must be 1. The same file can be submitted to every language.
LANGUAGE = os.environ["CLEF_LANGUAGE"]
DATASETS = {
    "fr": "CLEF-eHealth/PARHAF-CRF_filling-FR",
    "it": "CLEF-eHealth/eCREAM-CRF_filling-IT",
    "en": "CLEF-eHealth/eCREAM-CRF_filling-EN",
    "de": "CLEF-eHealth/GraSCCo-CRF_filling-DE",
}
ERROR_RATE = 0.3  # share of the documents that get errors
ENTRY_ERROR_RATE = 0.1  # in those documents, share of the other entries that are changed


class Model:
    SEEDS = [None]
    SYSTEM_NAME = "GoldKit"
    SYSTEM_DESCRIPTION = f"Reference annotations of the development set, errors in {ERROR_RATE:.0%} of the documents"

    def __init__(self):
        dev = load_dataset(DATASETS[LANGUAGE], split="dev")
        self.gold = {str(document["id"]): document for document in dev}
        # Values of each item in the development set, "unknown" or "not available" included
        self.values = {}
        for document in dev:
            for entries in document["crf"].values():
                for entry in entries or []:
                    self.values.setdefault(entry["item"], set()).add(entry["value"])
        self.values = {item: sorted(values) for item, values in self.values.items()}

    def set_seed(self, seed):
        self.random = random.Random(seed)

    def add_errors(self, crf):
        """Another value of the item: a wrong value, a missed value or a false positive. The
        supporting text loses its second half. One entry at least is changed."""
        entries = [entry for group in crf.values() for entry in group]
        first = self.random.randrange(len(entries)) if entries else None
        for index, entry in enumerate(entries):
            if index != first and self.random.random() >= ENTRY_ERROR_RATE:
                continue
            others = [value for value in self.values[entry["item"]] if value != entry["value"]]
            if others:
                entry["value"] = self.random.choice(others)
            words = entry["supporting_text"].split()
            entry["supporting_text"] = " ".join(words[: len(words) // 2])

    def predict(self, document_names, texts):
        documents = {}
        for name, text in zip(document_names, texts):
            # The parquet files give None for an empty group
            crf = {
                group: [dict(entry) for entry in entries or []]
                for group, entries in self.gold[name]["crf"].items()
            }
            if self.random.random() < ERROR_RATE:
                self.add_errors(crf)
            documents[name] = {"id": name, "text": text, "crf": crf}
        return documents
