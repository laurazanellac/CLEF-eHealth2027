import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# This system is for the French phase only
if os.environ.get("CLEF_LANGUAGE", "fr") != "fr":
    raise RuntimeError("This is the French starting kit. Submit it to the French phase.")

TRAIN_DATASET = "CLEF-eHealth/PARHAF-CRF_filling-FR"

# Words used to find the sentence supporting each class. NonApplicable has none, so its
# supporting text is always empty.
ANCHOR_KEYWORDS = {
    "ReponseComplete": ["réponse complète", "rémission complète", "disparition"],
    "ReponsePartielle": ["réponse partielle", "diminution", "régression"],
    "MaladieStable": ["stable", "stabilité", "stabilisation"],
    "MaladieProgressive": ["progression", "aggravation", "majoration", "évolutive", "nouvelle lésion", "nouvelles lésions"],
    "NonDetermine": ["non déterminé", "indéterminé", "difficile à évaluer", "non évaluable"],
}


def pick_supporting_text(text, predicted_class):
    """Sentence with the most keywords of the predicted class, empty if there is none."""
    keywords = ANCHOR_KEYWORDS.get(predicted_class, [])
    best_sentence, best_score = "", 0
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        score = sum(sentence.lower().count(keyword) for keyword in keywords)
        if score > best_score:
            best_sentence, best_score = sentence.strip(), score
    return best_sentence


class Model:
    # Seeds to evaluate this submission with. This is your choice, pick
    # whatever seeds you validated your model against. The results from
    # the first seed are used for the leaderboard, main metrics and detailed
    # results. An average of all the seeds is shown in a summary table at the
    # bottom of the detailed results.
    SEEDS = [13, 1, 41, 4]

    # Give your submission a name, this shows up on the leaderboard and in
    # the report. Optional, a default name is used if you leave it out.
    SYSTEM_NAME = "MyModel"
    SYSTEM_DESCRIPTION = "TF-IDF + Logistic Regression baseline"

    def __init__(self):
        """Load the train split of the language and compute its TF-IDF features. The
        classifiers are fit in set_seed()."""
        from datasets import load_dataset

        print("Initializing baseline: TF-IDF + Logistic Regression")
        train = load_dataset(TRAIN_DATASET, split="train").to_list()

        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
        self.train_features = self.vectorizer.fit_transform([document["text"] for document in train])

        # {(group, item): value in each train document}. The train split gives the items to
        # fill and their values. When an item is repeated, its first value is used.
        self.train_values = {}
        for i, document in enumerate(train):
            for group, entries in document["crf"].items():
                for entry in entries or []:
                    values = self.train_values.setdefault((group, entry["item"]), [None] * len(train))
                    if values[i] is None:
                        values[i] = entry["value"]

        self.classifiers = {}
        print(f"Trained on {len(train)} documents, {len(self.train_values)} item(s)")

    def set_seed(self, seed):
        """Called before each predict call, once per entry in SEEDS. Fits one classifier per
        item, on a bootstrap resample of the train split."""
        rng = np.random.RandomState(seed)
        n = self.train_features.shape[0]
        sample = np.arange(n) if seed is None else rng.randint(0, n, size=n)

        self.classifiers = {}
        for key, values in self.train_values.items():
            rows = [i for i in sample if values[i] is not None]
            labels = [values[i] for i in rows]
            if len(set(labels)) > 1:
                classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
                self.classifiers[key] = classifier.fit(self.train_features[rows], labels)
            else:
                # A single value in the train split: always answer it
                self.classifiers[key] = labels[0]

    def predict(self, document_names, texts):
        """
        Generates predictions for one run. Called once per seed by the evaluation
        platform (after set_seed(seed)), which handles all file I/O.

        Args:
            document_names: name of each document, parallel to texts. Your
                returned dict's keys must be exactly these names.
            texts: the document texts, in the same order as document_names.

        Returns:
            A dict of {document_name: document}, one entry per name in document_names.
            A document has the format of the datasets: {"id", "text", "crf"}.
        """
        print(f"Predicting over {len(texts)} documents")
        features = self.vectorizer.transform(texts)

        documents = {
            name: {"id": name, "text": text, "crf": {}} for name, text in zip(document_names, texts)
        }
        for (group, item), classifier in self.classifiers.items():
            if isinstance(classifier, str):
                values = [classifier] * len(texts)
            else:
                values = classifier.predict(features)

            for name, text, value in zip(document_names, texts, values):
                documents[name]["crf"].setdefault(group, []).append({
                    "item": item,
                    "value": str(value),
                    # Optional, evaluated separately from the ranking
                    "supporting_text": pick_supporting_text(text, value),
                })
        return documents
