import glob
import json
import math
import os
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# BERTScore of the French justification: not used in CLEF. True puts it back in the report.
USE_BERTSCORE = False

bert_score = None
if USE_BERTSCORE:
    try:
        import bert_score
        import bert_score.utils
    except ImportError:
        pass

if bert_score is not None:
    # bert_score fails on empty texts with this transformers, encode them here
    _orig_sent_encode = bert_score.utils.sent_encode

    def _sent_encode(tokenizer, sent):
        if sent.strip() == "":
            return tokenizer("", add_special_tokens=True)["input_ids"]
        return _orig_sent_encode(tokenizer, sent)

    bert_score.utils.sent_encode = _sent_encode

from schemas import (
    RESPONSE_ITEM,
    get_items,
    get_schema,
    get_valid_labels,
    has_justification,
    is_valid_value,
    normalize_value,
)


def _tokenize(text):
    """Lowercase word tokenization, shared by all token-based span metrics."""
    return re.findall(r"\b\w+\b", text.lower())


def entries_of(crf, item):
    """Entries of one item, whatever the group they are in"""
    return [entry for group in crf.values() for entry in group if entry["item"] == item]


# Names shown for what is not a value of the item
NUMBER = "number"  # any number: all the numbers of an item are one value
RIGHT_NUMBER, WRONG_NUMBER = "right number", "wrong number"
INVALID = "invalid value"  # not shown as written: it could repeat the text of the document
NO_VALUE = "no value"  # French: a document left without class
POOLED = "all items"  # German: the items have the same values, they are counted together
# Count together the items that all have the same values (German) in the per-value table and
# the confusion matrix. Off: each item has its own rows and its own matrix.
POOL_SAME_VALUES = False


class CRFEvaluator:
    """Loads the predictions and the references, aligns them by document name, and scores the
    values of the items in the same way in every language.

    Both have the format of the datasets: {<group>: [{item, value, supporting_text}]}."""

    def __init__(self, prediction_file, reference_dir):
        # Load predictions
        with open(prediction_file, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.predictions = self.data["Systems"]
        self.evaluation_name = self.data["Evaluation"]

        # Document names (reference filenames without extension) are the source of
        # truth for matching predictions to references - not directory sort order.
        ref_files = sorted(glob.glob(os.path.join(reference_dir, "*.json")))
        if not ref_files:
            raise ValueError(f"No JSON files found in {reference_dir}")

        self.document_names = [os.path.splitext(os.path.basename(f))[0] for f in ref_files]
        self.references = []
        for ref_file in ref_files:
            with open(ref_file, "r", encoding="utf-8") as f:
                self.references.append(json.load(f)["crf"])
        self.num_documents = len(self.references)
        print(f"Loaded {self.num_documents} reference document(s)")
        self._check_references()

        # Validate each run's Content (a {document_name: crf} map) has exactly the
        # same document names as the references, and reorder it into a list
        # positionally aligned with self.document_names / self.references.
        for system_name, system in self.predictions.items():
            for pred in system["Predictions"]:
                content_by_name = pred["Content"]

                missing = [name for name in self.document_names if name not in content_by_name]
                if missing:
                    raise ValueError(
                        f"System '{system_name}': Content is missing document(s): {missing}"
                    )
                extra = [name for name in content_by_name if name not in self.document_names]
                if extra:
                    raise ValueError(
                        f"System '{system_name}': Content has document(s) with no matching "
                        f"reference: {extra}"
                    )

                pred["Content"] = [content_by_name[name] for name in self.document_names]

        # The items are counted together when they all have the same values
        items = get_schema()["items"].values()
        self.pooled = POOL_SAME_VALUES and len(items) > 1 and len({(tuple(spec["values"]), spec["number"]) for spec in items}) == 1

    def _check_references(self):
        """Warn when the references contain something schemas.py doesn't list"""
        items = set(get_items())
        problems = set()
        for crf in self.references:
            for entry in (entry for group in crf.values() for entry in group):
                if entry["item"] not in items:
                    problems.add(f"item '{entry['item']}'")
                elif not is_valid_value(entry["item"], entry["value"]):
                    problems.add(f"value '{entry['value']}' of '{entry['item']}'")
        for problem in sorted(problems):
            print(f"WARNING: references: {problem} is missing from schemas.py")

    def _get_run_content(self, system_name, run_idx):
        return self.predictions[system_name]["Predictions"][run_idx]["Content"]

    def _answers(self, system_name, run_idx):
        """Yield (item, valid answers of the reference, predicted answer) for each item of
        each document. A prediction with no information is None, a reference is empty."""
        raise NotImplementedError

    @staticmethod
    def _prf(counts):
        tp, predicted, gold = counts["tp"], counts["predicted"], counts["gold"]
        return {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / gold if gold else 0.0,
            "f1": 2 * tp / (predicted + gold) if (predicted + gold) else 0.0,
            "support": gold,
        }

    @staticmethod
    def _label(item, value):
        """How a value is shown: a valid value as it is, any number as "number"."""
        if isinstance(value, float):
            return NUMBER
        if value in get_schema()["items"][item]["values"]:
            return value
        return INVALID if value else NO_VALUE

    def _group(self, item):
        """Table and matrix where the values of an item are counted"""
        return POOLED if self.pooled else item

    def _groups(self):
        return [POOLED] if self.pooled else get_items()

    @staticmethod
    def _group_values(group):
        """Values listed for an item, or for all the items together"""
        spec = get_schema()["items"][get_items()[0] if group == POOLED else group]
        return spec["values"] + ([NUMBER] if spec["number"] else [])

    def compute_metrics(self, system_name, run_idx=0):
        """Scores of one run, with what the report shows of them.

        An item is counted when the reference or the system fills it. The items that both
        leave without information are not counted: they are the vast majority, and a system
        that never fills anything would otherwise score about 0.9. In French, every document
        has a class, so a document left without one is a wrong answer."""
        new_counts = lambda: {"tp": 0, "predicted": 0, "gold": 0}
        total, counted = new_counts(), 0
        per_item = {item: new_counts() for item in get_items()}
        per_value = defaultdict(new_counts)
        matrix, errors = Counter(), Counter()
        empty = get_schema()["no_information"]

        for item, gold, predicted in self._answers(system_name, run_idx):
            filled = predicted is not None
            correct = filled and predicted in gold
            # When the reference has several values, any of them is right
            gold_label = self._label(item, predicted if correct else gold[0]) if gold else None
            predicted_label = self._label(item, predicted) if filled else None
            group = self._group(item)

            for counts in (total, per_item[item]):
                counts["tp"] += correct
                counts["predicted"] += filled
                counts["gold"] += bool(gold)
            if gold:
                per_value[(group, gold_label)]["gold"] += 1
                per_value[(group, gold_label)]["tp"] += correct
            if filled:
                per_value[(group, predicted_label)]["predicted"] += 1
            counted += bool(gold) or filled

            # The matrix tells a right number from a wrong one
            column = predicted_label
            if predicted_label == NUMBER:
                column = RIGHT_NUMBER if correct else WRONG_NUMBER
            matrix[(group, gold_label or empty, column or empty)] += 1
            if not correct and (gold or filled):
                errors[(item, gold_label, column)] += 1

        micro = self._prf(total)
        return {
            "micro_precision": micro["precision"],
            "micro_recall": micro["recall"],
            "micro_f1": micro["f1"],
            "accuracy": total["tp"] / counted if counted else 0.0,
            "support": total["gold"],
            "per_item": {item: self._prf(counts) for item, counts in per_item.items()},
            "per_value": {key: self._prf(counts) for key, counts in per_value.items()},
            "matrix": matrix,
            "errors": errors,
        }

    @staticmethod
    def _average_rows(scores, metrics):
        """MACRO, WEIGHTED and MICRO rows under a table. MACRO gives the same weight to each
        row the references contain, WEIGHTED weights them by their support, and MICRO is
        computed over every item of every document: it is the score of Main Metrics."""
        support = sum(s["support"] for s in scores)
        rows = []
        for name in ("MACRO AVG", "WEIGHTED AVG"):
            weights = [s["support"] for s in scores] if name == "WEIGHTED AVG" and support else None
            row = {
                key: float(np.average([s[key] for s in scores] or [0.0], weights=weights))
                for key in ("precision", "recall", "f1")
            }
            rows.append((name, {**row, "support": support, "aggregate": True}))
        rows.append(("MICRO AVG", {
            "precision": metrics["micro_precision"], "recall": metrics["micro_recall"],
            "f1": metrics["micro_f1"], "support": support, "aggregate": True,
        }))
        return rows

    @staticmethod
    def _by_f1(row):
        return -1 if row[1].get("excluded") else row[1]["f1"]

    def get_item_ranking(self, metrics):
        """Scores per item, best first. An item the references never fill has no score."""
        ranking = [
            (item, scores if scores["support"] else {"excluded": True})
            for item, scores in metrics["per_item"].items()
        ]
        ranking.sort(key=self._by_f1, reverse=True)
        measured = [scores for _, scores in ranking if not scores.get("excluded")]
        return ranking + self._average_rows(measured, metrics)

    def get_value_ranking(self, metrics):
        """Scores per value of each item, best first within each item. A value the references
        don't contain is listed without score."""
        ranking, measured = [], []
        for group in self._groups():
            rows = []
            for value in self._group_values(group):
                scores = metrics["per_value"].get((group, value))
                if scores and scores["support"]:
                    rows.append((value, {**scores, "group": group}))
                    measured.append(scores)
                else:
                    rows.append((value, {"excluded": True, "group": group}))
            ranking += sorted(rows, key=self._by_f1, reverse=True)
        return ranking + self._average_rows(measured, metrics)

    def _matrix_labels(self, metrics, group):
        """Rows and columns of the matrix of an item: its values, plus what is not a value when
        some answers are one of them. A number is split into right and wrong in the columns."""
        empty = get_schema()["no_information"]
        values = self._group_values(group)
        present = lambda label, side: any(key[0] == group and key[side] == label for key in metrics["matrix"])
        rows = values + [label for label in (empty, INVALID) if label and present(label, 1)]
        columns = [value for value in values if value != NUMBER]
        if NUMBER in values:
            columns += [RIGHT_NUMBER, WRONG_NUMBER]
        columns += [label for label in (empty, INVALID, NO_VALUE) if label and present(label, 2)]
        return rows, columns

    def plot_confusion_matrices(self, metrics):
        """One confusion matrix per item, or one for all the items together when they are
        pooled: the reference in rows, the prediction in columns. The colours are the share of
        each row, the numbers are counts."""
        groups = self._groups()
        layouts = {group: self._matrix_labels(metrics, group) for group in groups}
        # Small matrices (German: yes, no, not available) fit four to a line
        small = max(len(columns) for _, columns in layouts.values()) <= 4
        n_columns = min(len(groups), 4 if small else 3)
        n_rows = math.ceil(len(groups) / n_columns)
        single = len(groups) == 1
        fig, axes = plt.subplots(
            n_rows, n_columns, squeeze=False,
            figsize=(9, 7) if single else ((4.5, 4) if small else (6.5, 5.5)) * np.array([n_columns, n_rows]),
        )
        for ax, group in zip(axes.flat, groups):
            rows, columns = layouts[group]
            counts = np.array([[metrics["matrix"][(group, row, column)] for column in columns] for row in rows])
            shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
            sns.heatmap(
                shares, annot=counts, fmt="d", cmap="Blues", vmin=0, vmax=1, cbar=single,
                xticklabels=columns, yticklabels=rows, linewidths=0.5, linecolor="white", ax=ax,
            )
            ax.set_title(f"All the {len(get_items())} items" if group == POOLED else group, fontsize=13)
            ax.set_xlabel("Prediction")
            ax.set_ylabel("Reference")
            ax.tick_params(axis="x", labelrotation=45)
            plt.setp(ax.get_xticklabels(), ha="right")
            ax.tick_params(axis="y", labelrotation=0)
        for ax in axes.flat[len(groups):]:
            ax.axis("off")
        fig.tight_layout()
        return fig

    def get_error_patterns_df(self, metrics, top_n=20):
        """Most frequent errors. Numbers and invalid values are not shown as written, only
        that they are wrong."""
        empty = get_schema()["no_information"]
        rows = []
        for (item, gold, predicted), count in metrics["errors"].most_common(top_n):
            if predicted in (None, NO_VALUE):
                error_type = "Missed Value"
            elif predicted == INVALID:
                error_type = "Invalid Value"
            elif gold is None:
                error_type = "False Positive"
            else:
                error_type = "Wrong Value"
            rows.append({
                "Item": item,
                "Reference": gold or empty,
                "Prediction": predicted or empty,
                "Count": count,
                "Error Type": error_type,
            })
        return pd.DataFrame(rows)


class ItemEvaluator(CRFEvaluator):
    """
    Evaluator for the German, Italian and English CRF: several items per document, most of
    them with no information in the text ("not available" or "unknown").
    """

    def _answers(self, system_name, run_idx):
        for gold_crf, pred_crf in zip(self.references, self._get_run_content(system_name, run_idx)):
            for item in get_items():
                gold = []
                for entry in entries_of(gold_crf, item):
                    value = normalize_value(item, entry["value"])
                    if value is not None and value not in gold:
                        gold.append(value)
                # Only the first answer counts, so listing several values can't help
                predicted = next(
                    (normalize_value(item, entry["value"]) for entry in entries_of(pred_crf, item)), None
                )
                yield item, gold, predicted


class ResponseToTreatmentEvaluator(CRFEvaluator):
    """
    Evaluator for the French CRF: one item per document, the response to treatment (6 RECIST
    classes), plus the passages of the report that support it.

    Every document has exactly one class, and the six classes are all counted, so the
    micro-averaged F1 is the classification accuracy. A document can have zero, one, or
    several supporting passages; when there are several, their texts are concatenated into a
    single context.

    The metrics are the ones of the PARTAGES CU5b evaluation.
    """

    def __init__(self, prediction_file, reference_dir, compute_bertscore=USE_BERTSCORE):
        super().__init__(prediction_file, reference_dir)
        self.compute_bertscore = compute_bertscore and bert_score is not None

        self.reference_documents = []
        for name, crf in zip(self.document_names, self.references):
            class_name, context = self._parse_crf(crf)
            if not class_name:
                raise ValueError(f"No '{RESPONSE_ITEM}' in reference document '{name}'")
            self.reference_documents.append({"key": name, "class_name": class_name, "context": context})

        for system in self.predictions.values():
            for pred in system["Predictions"]:
                parsed = [self._parse_crf(crf) for crf in pred["Content"]]
                pred["Content"] = [{"class_name": c, "context": t} for c, t in parsed]

        # The justification is evaluated only when the system gives some
        self.predictions_have_justification = has_justification() and any(
            document["context"].strip()
            for system in self.predictions.values()
            for pred in system["Predictions"]
            for document in pred["Content"]
        )

        self.all_labels = sorted(get_valid_labels())
        self._bert_scorer = None

    @staticmethod
    def _parse_crf(crf):
        """Class and justification of a document. The entries of the item have the same value
        and one passage each, in the order of the text."""
        entries = entries_of(crf, RESPONSE_ITEM)
        class_name = next((entry["value"] for entry in entries if entry["value"]), "")
        context = " ".join(entry["supporting_text"] for entry in entries if entry.get("supporting_text"))
        return class_name, context

    def _get_system_run(self, system_name, run_idx):
        system = self.predictions[system_name]
        try:
            return system["Predictions"][run_idx]
        except IndexError as exc:
            raise IndexError(
                f"Run index {run_idx} out of range for system '{system_name}'"
            ) from exc

    def _align_documents(self, system_name, run_idx=0):
        """Align a run's predicted documents with reference documents by position.

        Content was already validated and reordered by document name into this
        positional alignment in __init__, so predictions and references are
        guaranteed to be the same length and in matching order here."""
        run = self._get_system_run(system_name, run_idx)
        content = run.get("Content", [])

        aligned = []
        for document, ref_doc in zip(content, self.reference_documents):
            aligned.append({
                "key": ref_doc["key"],
                "gold_class": ref_doc["class_name"],
                "pred_class": document.get("class_name", "") or "",
                "gold_context": ref_doc["context"],
                "pred_context": document.get("context", "") or "",
            })
        return aligned

    def _answers(self, system_name, run_idx):
        """The class of each document, compared as written. A document left without class
        counts as answered, wrongly."""
        for doc in self._align_documents(system_name, run_idx):
            yield RESPONSE_ITEM, [doc["gold_class"]], doc["pred_class"]

    # --- Span (justification) metrics ---------------------------------------

    @staticmethod
    def _token_multiset_scores(gold_text, pred_text):
        """Token Dice-F1 and Jaccard-IoU between two texts (multiset of tokens)."""
        gold_tokens = Counter(_tokenize(gold_text))
        pred_tokens = Counter(_tokenize(pred_text))

        if not gold_tokens and not pred_tokens:
            return 1.0, 1.0, True  # dice, iou, exact_match

        intersection = sum((gold_tokens & pred_tokens).values())
        union = sum((gold_tokens | pred_tokens).values())
        total = sum(gold_tokens.values()) + sum(pred_tokens.values())

        dice = 2 * intersection / total if total > 0 else 0.0
        iou = intersection / union if union > 0 else 0.0
        exact_match = gold_tokens == pred_tokens

        return dice, iou, exact_match

    @staticmethod
    def _has_gold_span(doc):
        return bool((doc.get("gold_context") or "").strip())

    @staticmethod
    def _token_counts(doc):
        """True/false positive and false negative token counts for one document.

        A document whose reference and prediction are both empty contributes nothing to any
        of the three, so correctly producing no justification neither helps nor hurts the
        pooled scores. A prediction on a document that needed none is all false positives,
        and a missing prediction where one was needed is all false negatives."""
        gold = Counter(_tokenize(doc["gold_context"] or ""))
        pred = Counter(_tokenize(doc["pred_context"] or ""))
        return (
            sum((gold & pred).values()),
            sum((pred - gold).values()),
            sum((gold - pred).values()),
        )

    def _span_scores(self, docs):
        """Justification metrics over a set of documents.

        Precision, Recall, F1 and IoU pool token counts across the documents first and
        divide once, so they are micro figures and a correct abstention is invisible to
        them. Accuracy and Exact Match are per-document rates: Accuracy counts a correct
        abstention as right, Exact Match is restricted to the documents that actually need
        a justification."""
        gold_docs = [doc for doc in docs if self._has_gold_span(doc)]

        tp = fp = fn = 0
        for doc in docs:
            doc_tp, doc_fp, doc_fn = self._token_counts(doc)
            tp += doc_tp
            fp += doc_fp
            fn += doc_fn

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0

        span_accuracy = float(np.mean([
            self._token_multiset_scores(d["gold_context"], d["pred_context"])[2] for d in docs
        ])) if docs else 0.0
        exact_match = float(np.mean([
            self._token_multiset_scores(d["gold_context"], d["pred_context"])[2] for d in gold_docs
        ])) if gold_docs else 0.0

        return {
            "token_precision": precision,
            "token_recall": recall,
            "token_f1": f1,
            "token_iou": iou,
            # Named span_accuracy, not accuracy: compute_metrics merges this dict over the
            # classification one, and a bare "accuracy" would silently replace it.
            "span_accuracy": span_accuracy,
            "exact_match": exact_match,
            "support": len(docs),
            "gold_span_support": len(gold_docs),
        }

    def _joint_scores(self, docs):
        """Class and justification together, over every document passed. Each document keeps
        its justification score only when the class is right, so a correct class with no
        justification needed and none given counts as a complete answer."""
        if not docs:
            return {"joint_token_f1": 0.0, "joint_exact_match": 0.0, "joint_support": 0}

        token_f1, exact = [], []
        for doc in docs:
            if doc["gold_class"] != doc["pred_class"]:
                token_f1.append(0.0)
                exact.append(0.0)
                continue
            dice, _, is_exact = self._token_multiset_scores(doc["gold_context"], doc["pred_context"])
            token_f1.append(dice)
            exact.append(1.0 if is_exact else 0.0)

        return {
            "joint_token_f1": float(np.mean(token_f1)),
            "joint_exact_match": float(np.mean(exact)),
            "joint_support": len(docs),
        }

    def _compute_span_metrics(self, aligned):
        """Justification metrics plus the joint class-and-justification figures."""
        metrics = self._span_scores(aligned)
        metrics.update(self._joint_scores(aligned))
        metrics["bert_score_f1"] = self._compute_bert_score_f1(aligned) if self.compute_bertscore else None
        return metrics

    def _compute_bert_score_f1(self, aligned):
        """Mean BERTScore F1, with both-empty pairs scored 1.0 like _token_multiset_scores
        does. One-sided-empty pairs still go through the library, since that's a real mismatch."""
        scores = [None] * len(aligned)
        to_score_idx, pred_texts, gold_texts = [], [], []

        for i, doc in enumerate(aligned):
            gold_text = doc["gold_context"] or ""
            pred_text = doc["pred_context"] or ""
            if not gold_text and not pred_text:
                scores[i] = 1.0
            else:
                to_score_idx.append(i)
                pred_texts.append(pred_text)
                gold_texts.append(gold_text)

        if to_score_idx:
            try:
                if self._bert_scorer is None:
                    self._bert_scorer = bert_score.BERTScorer(
                        rescale_with_baseline=True, lang="fr", device="cpu"
                    )
                _, _, f_scores = self._bert_scorer.score(pred_texts, gold_texts)
                for idx, f_score in zip(to_score_idx, f_scores.tolist()):
                    scores[idx] = f_score
            except Exception as exc:
                print(f"WARNING: BERTScore computation failed, skipping: {exc}")
                return None

        return float(np.mean(scores)) if scores else 0.0

    # --- Public API -----------------------------------------------------

    def compute_metrics(self, system_name, run_idx=0):
        """The scores of the class, the same as in the other languages, and the ones of the
        justification when the system gives some. Every document has exactly one class, so
        Micro-F1, Precision, Recall and Accuracy are all the proportion of right classes."""
        metrics = super().compute_metrics(system_name, run_idx)
        if self.predictions_have_justification:
            aligned = self._align_documents(system_name, run_idx)
            metrics.update(self._compute_span_metrics(aligned))
            metrics["aligned"] = aligned
        return metrics

    def _compute_span_per_class(self, aligned):
        """Every justification and joint figure, grouped by each document's gold class. A
        figure with nothing to measure is None, not zero."""
        docs_by_class = defaultdict(list)
        for doc in aligned:
            docs_by_class[doc["gold_class"]].append(doc)

        per_class = {}
        for label in self.all_labels:
            docs = docs_by_class.get(label, [])
            scores = {**self._span_scores(docs), **self._joint_scores(docs)}
            # Neither the references nor the system have a passage for this class
            if not any(any(self._token_counts(doc)) for doc in docs):
                scores.update(dict.fromkeys(("token_precision", "token_recall", "token_f1", "token_iou")))
            if not scores["gold_span_support"]:
                scores["exact_match"] = None
            per_class[label] = scores
        return per_class

    def _aggregate_rows(self, per_class, keys, weight_key, overall):
        """MACRO, WEIGHTED and MICRO rows shared by the justification and joint tables.

        MACRO gives each class one vote, WEIGHTED averages the per-class scores by their
        support, both without the classes that have no value, and MICRO is the figure computed over every document at once, which is what
        Main Metrics reports."""
        total = sum(per_class[label][weight_key] for label in self.all_labels)

        macro, weighted = {}, {}
        for key in keys:
            measured = [
                (per_class[label][key], per_class[label][weight_key])
                for label in self.all_labels
                if per_class[label][weight_key] and per_class[label][key] is not None
            ]
            values, weights = zip(*measured) if measured else ((0.0,), (1,))
            macro[key] = float(np.mean(values))
            weighted[key] = float(np.average(values, weights=weights))
        micro = {key: overall[key] for key in keys}

        rows = []
        for name, values in (("MACRO AVG", macro), ("WEIGHTED AVG", weighted), ("MICRO AVG", micro)):
            rows.append((name, {**values, weight_key: total, "aggregate": True}))
        return rows

    SPAN_KEYS = ["token_precision", "token_recall", "token_f1", "token_iou", "span_accuracy", "exact_match"]
    JOINT_KEYS = ["joint_token_f1", "joint_exact_match"]

    def get_span_ranking(self, metrics):
        """Per-class justification metrics, sorted by Token F1, with MACRO, WEIGHTED and
        MICRO rows appended.

        A class absent from the references shows no numbers at all. Exact Match is computed only
        over the documents of that class which carry a gold justification, so its population
        is smaller than the Support shown; the report says so alongside the table."""
        per_class = self._compute_span_per_class(metrics["aligned"])

        ranking = []
        for label in self.all_labels:
            data = per_class[label]
            if not data["support"]:
                ranking.append((label, {"excluded": True}))
            else:
                ranking.append((label, {**{k: data[k] for k in self.SPAN_KEYS}, "support": data["support"]}))

        # The classes without a Token F1 come last, then the ones absent from the references
        ranking.sort(
            key=lambda x: -2 if x[1].get("excluded") else -1 if x[1]["token_f1"] is None else x[1]["token_f1"],
            reverse=True,
        )
        ranking.extend(self._aggregate_rows(per_class, self.SPAN_KEYS, "support", metrics))
        return ranking

    def get_class_span_ranking(self, metrics):
        """Per-class joint figures: the justification score kept only when the class is
        right, over every document of that class, with the same aggregate rows."""
        per_class = self._compute_span_per_class(metrics["aligned"])

        ranking = []
        for label in self.all_labels:
            data = per_class[label]
            if not data["joint_support"]:
                ranking.append((label, {"excluded": True}))
            else:
                ranking.append((label, {
                    **{k: data[k] for k in self.JOINT_KEYS},
                    "joint_support": data["joint_support"],
                }))

        ranking.sort(key=lambda x: -1 if x[1].get("excluded") else x[1]["joint_token_f1"], reverse=True)
        ranking.extend(self._aggregate_rows(per_class, self.JOINT_KEYS, "joint_support", metrics))
        return ranking
