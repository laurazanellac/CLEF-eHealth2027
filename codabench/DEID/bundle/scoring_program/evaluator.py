import glob
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_curve,
    auc,
)
from sklearn.preprocessing import MultiLabelBinarizer
from collections import defaultdict

from schemas import (
    get_role_entity_mapping,
    get_role_group,
    get_valid_labels,
    get_valid_role_values,
)
from validate import validate_label_format


def to_internal(span):
    """Entity used by the evaluator, from a span in the format of the datasets.

    The detailed type is kept as the entity's role when the category has one to evaluate. On
    any other category it is dropped, so that category stays off the role axis of the report
    instead of being scored on a role it never has."""
    label = span["pii_type_category"]
    return {
        "begin": span["begin"],
        "end": span["end"],
        "label": label,
        "text": span["text"],
        "role": (span.get("pii_type_detail") or None) if get_role_group(label) else None,
    }


class NEREvaluator:
    """
    NER Evaluator with character-level overlap matching and multilabel support
    """

    def __init__(
        self,
        prediction_file,
        reference_dir,
        threshold=1.0,
        target_entities=None,
    ):
        self.threshold = threshold

        # Load predictions
        with open(prediction_file, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.predictions = self.data["Systems"]
        self.evaluation_name = self.data["Evaluation"]

        valid_labels = get_valid_labels()

        # Load references (format of the datasets) - directory with one file per document.
        # Document names (reference filenames without extension) are the source of
        # truth for matching predictions to references - not directory sort order.
        ref_files = sorted(glob.glob(os.path.join(reference_dir, "*.json")))
        if not ref_files:
            raise ValueError(f"No JSON files found in {reference_dir}")

        self.document_names = [os.path.splitext(os.path.basename(f))[0] for f in ref_files]
        self.ref_data_list = []

        for ref_file in ref_files:
            with open(ref_file, "r", encoding="utf-8") as f:
                self.ref_data_list.append(json.load(f))

        self.num_documents = len(self.ref_data_list)
        print(f"Loaded {self.num_documents} reference document(s)")

        # Validate structural format, drop out-of-schema labels, and reorder
        # each run's Content (a {document_name: entities} map) into a list
        # aligned with self.document_names / self.ref_data_list.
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

                filtered_content = []
                for doc_name in self.document_names:
                    kept_annotations = []
                    for entity_idx, entity in enumerate(content_by_name[doc_name]):
                        structural_errors, schema_errors = validate_label_format(
                            entity, entity_idx, valid_labels
                        )
                        if structural_errors:
                            raise ValueError(
                                f"Invalid prediction label(s) in system '{system_name}': "
                                + "; ".join(structural_errors)
                            )
                        if schema_errors:
                            for err in schema_errors:
                                print(f"WARNING: system '{system_name}': {err}")
                            continue
                        kept_annotations.append(to_internal(entity))
                    filtered_content.append(kept_annotations)
                pred["Content"] = filtered_content

        # Check if any predictions have roles across all systems and runs
        self.predictions_have_roles = any(
            entity["role"]
            for system in self.predictions.values()
            for pred in system["Predictions"]
            for doc_entities in pred["Content"]
            for entity in doc_entities
        )

        # Parse the references (all documents)
        self._parse_references()

        # Convert to BIO labels (all documents)
        self._convert_references_to_bio()

        # Extract labels that are present in references and predictions
        self.all_labels = self._extract_unique_labels_from_data()

        # Extract entity types
        self.entity_types = self._extract_entity_types()

        # Target entities for document-level evaluation
        # If None, use all entity types found in the data
        self.target_entities = (
            target_entities if target_entities is not None else list(self.entity_types)
        )

        self.label_to_id = {label: i for i, label in enumerate(self.all_labels)}

        # MultiLabelBinarizer for multilabel metrics
        self.mlb = MultiLabelBinarizer(classes=self.all_labels)
        self.mlb.fit([self.all_labels])


    def _parse_references(self):
        """Extract text and annotations from the reference documents"""
        self.reference_texts = []
        self.reference_annotations_list = []

        valid_labels = get_valid_labels()
        valid_roles = get_valid_role_values()

        for document_name, ref_data in zip(self.document_names, self.ref_data_list):
            text = ref_data.get("text")
            if not text:
                raise ValueError(f"Reference document '{document_name}' has no text")
            self.reference_texts.append(text)

            doc_annotations = []
            for entity_idx, span in enumerate(ref_data["spans"]):
                structural_errors, schema_errors = validate_label_format(
                    span, entity_idx, valid_labels
                )
                if structural_errors:
                    raise ValueError(
                        f"Invalid reference label(s) in '{document_name}': "
                        + "; ".join(structural_errors)
                    )
                if schema_errors:
                    for err in schema_errors:
                        print(f"WARNING: reference document '{document_name}': {err}")
                    continue

                entity = to_internal(span)
                if entity["role"] and entity["role"] not in valid_roles[get_role_group(entity["label"])]:
                    print(
                        f"WARNING: reference document '{document_name}': entity {entity_idx}: "
                        f"pii_type_detail '{entity['role']}' is missing from schemas.py"
                    )
                doc_annotations.append(entity)
            self.reference_annotations_list.append(doc_annotations)

        # Check if ANY roles exist in reference data
        self.reference_has_roles = any(
            ann["role"] for doc_anns in self.reference_annotations_list for ann in doc_anns
        )


    def _tokenize_text(self, text):
        """Simple whitespace tokenization with position tracking"""
        tokens = []
        positions = []

        current_token = ""
        token_start = 0

        for i, char in enumerate(text):
            if char.isspace():
                if current_token:
                    tokens.append(current_token)
                    positions.append((token_start, i))
                    current_token = ""
                token_start = i + 1
            else:
                if not current_token:
                    token_start = i
                current_token += char

        if current_token:
            tokens.append(current_token)
            positions.append((token_start, len(text)))

        return tokens, positions


    def _convert_references_to_bio(self):
        """Convert character offsets to BIO token labels for all documents."""
        self.reference_bio_multilabel_list = []

        for text, annotations in zip(self.reference_texts, self.reference_annotations_list):
            bio_labels = self._annotations_to_bio(annotations, text)

            self.reference_bio_multilabel_list.append(bio_labels)


    def _annotations_to_bio(self, annotations, text):
        """Convert character-offset annotations to BIO labels"""
        tokens, positions = self._tokenize_text(text)

        # Each token gets a list of labels
        bio_labels = [[] for _ in range(len(tokens))]

        for ann in annotations:
            ann_start = ann["begin"]
            ann_end = ann["end"]
            label = ann["label"]

            overlapping_tokens = []

            # Find tokens that overlap this annotation
            for i, (tok_start, tok_end) in enumerate(positions):
                if tok_start < ann_end and tok_end > ann_start:
                    overlapping_tokens.append(i)

            # Assign BIO tags
            for idx, token_idx in enumerate(overlapping_tokens):
                if idx == 0:
                    bio_labels[token_idx].append(f"B-{label}")
                else:
                    bio_labels[token_idx].append(f"I-{label}")

        # If a token has no labels, give it ["O"]
        for i in range(len(bio_labels)):
            if len(bio_labels[i]) == 0:
                bio_labels[i] = ["O"]

        return bio_labels


    def _extract_unique_labels_from_data(self):
        """Extract only labels that actually exist"""
        labels = set()

        # From references (all documents)
        for bio_labels in self.reference_bio_multilabel_list:
            for token_labels in bio_labels:
                labels.update(token_labels)

        # From predictions
        for system_name in self.predictions:
            for pred in self.predictions[system_name]["Predictions"]:
                content = pred["Content"]

                for doc_idx, doc_annotations in enumerate(content):
                    if doc_idx < len(self.reference_texts):
                        pred_bio = self._annotations_to_bio(
                            doc_annotations, self.reference_texts[doc_idx]
                        )
                        for token_labels in pred_bio:
                            labels.update(token_labels)

        # Sort: O first, then B- labels, then I- labels
        sorted_labels = []

        if "O" in labels:
            sorted_labels.append("O")
            labels.remove("O")

        entity_types = set()
        for label in labels:
            if label.startswith("B-") or label.startswith("I-"):
                entity_types.add(label.split("-", 1)[1])

        for e in sorted(entity_types):
            b_label = f"B-{e}"
            i_label = f"I-{e}"

            if b_label in labels:
                sorted_labels.append(b_label)
            if i_label in labels:
                sorted_labels.append(i_label)

        return sorted_labels


    def _extract_entity_types(self):
        """Extract entity types (without B-/I- prefixes)"""
        entity_types = set()

        for label in self.all_labels:
            if label.startswith("B-") or label.startswith("I-"):
                entity_types.add(label.split("-", 1)[1])

        return sorted(entity_types)


    @staticmethod
    def _entity_type_inventory(measured):
        """Every entity type the report lists, whether or not this split contains it.

        A type in the schema but absent from the data still gets a row, so the report
        shows the full set of types that were evaluated rather than only the ones the
        split happened to contain. Such a type has no score, so its row carries no
        numbers.
        """
        return sorted(set(measured) | get_valid_labels())


    @staticmethod
    def _token_label_inventory(measured):
        """Every token label the report lists, B- and I- for each schema entity type."""
        inventory = set(measured)
        for label in get_valid_labels():
            inventory.add(f"B-{label}")
            inventory.add(f"I-{label}")
        return sorted(inventory)


    def _flatten_labels(self, label_sequences):
        """Flatten multilabel sequences to list of label sets"""
        return [label_set for sequence in label_sequences for label_set in sequence]


    def _calculate_char_dice(self, ref_start, ref_end, pred_start, pred_end):
        """Calculate Dice coefficient based on character overlap"""
        overlap_start = max(ref_start, pred_start)
        overlap_end = min(ref_end, pred_end)

        if overlap_start >= overlap_end:
            return 0.0

        overlap_chars = overlap_end - overlap_start
        ref_chars = ref_end - ref_start
        pred_chars = pred_end - pred_start

        dice = 2 * overlap_chars / (ref_chars + pred_chars)
        return dice


    def _get_entity_role(self, entity):
        """Extract the role (detailed type) from an entity, if any, with its group"""
        if entity["role"]:
            return (get_role_group(entity["label"]), entity["role"])
        return (None, None)


    def _compute_role_metrics(self, pred_docs, ref_docs):
        """Role accuracy over matched entities, and over every role-bearing gold entity.

        accuracy_role_entities isolates role classification, since it only counts
        the entities the system actually matched. accuracy_role_total also carries
        the cost of the role-bearing entities the system never found.
        """
        total = matched = correct = 0

        for _, _, gold_role, predicted_role in self._iter_role_outcomes(pred_docs, ref_docs):
            total += 1
            if predicted_role is None:
                continue
            matched += 1
            if predicted_role == gold_role:
                correct += 1

        return {
            "accuracy_role_entities": correct / matched if matched else 0.0,
            "accuracy_role_total": correct / total if total else 0.0,
            "matched": matched,
            "support": total,
        }

    def _iter_role_outcomes(self, pred_docs, ref_docs):
        """Yield (entity type, role group, gold role, predicted role) per role-bearing
        gold entity.

        The role group is the field the gold role came from, RolePER, RoleLOC or
        RoleNUM. The predicted role is None when the entity was never matched, and
        "No Detail" when it was matched but the prediction carries no role.
        Entities are only matched within their own document.
        """
        for pred_annotations, ref_annotations in zip(pred_docs, ref_docs):
            ref_by_type = defaultdict(list)
            pred_by_type = defaultdict(list)

            for ann in ref_annotations:
                ref_by_type[ann["label"]].append(ann)

            for ann in pred_annotations:
                pred_by_type[ann["label"]].append(ann)

            for entity_type in sorted(set(ref_by_type) | set(pred_by_type)):
                pred_entities = pred_by_type.get(entity_type, [])

                for ref_entity in ref_by_type.get(entity_type, []):
                    role_group, gold_role = self._get_entity_role(ref_entity)
                    if not gold_role:
                        continue

                    best_dice = 0
                    best_pred = None
                    for pred_entity in pred_entities:
                        dice = self._calculate_char_dice(
                            ref_entity["begin"], ref_entity["end"],
                            pred_entity["begin"], pred_entity["end"],
                        )
                        if dice > best_dice:
                            best_dice = dice
                            best_pred = pred_entity

                    if best_dice >= self.threshold and best_pred is not None:
                        predicted = self._get_entity_role(best_pred)[1] or "No Detail"
                    else:
                        predicted = None

                    yield entity_type, role_group, gold_role, predicted

    @staticmethod
    def _role_accuracies(counts):
        """Turn correct/matched/total counts into the two role accuracies."""
        return {
            "accuracy_role_entities": counts["correct"] / counts["matched"] if counts["matched"] else 0.0,
            "accuracy_role_total": counts["correct"] / counts["total"] if counts["total"] else 0.0,
            "matched": counts["matched"],
            "support": counts["total"],
        }

    def _get_role_type_metrics(self, pred_docs, ref_docs):
        """Role accuracy per gold role value."""
        counts = defaultdict(lambda: {"correct": 0, "matched": 0, "total": 0})

        for _, _, gold_role, predicted_role in self._iter_role_outcomes(pred_docs, ref_docs):
            counts[gold_role]["total"] += 1
            if predicted_role is None:
                continue
            counts[gold_role]["matched"] += 1
            if predicted_role == gold_role:
                counts[gold_role]["correct"] += 1

        return {role: self._role_accuracies(c) for role, c in sorted(counts.items())}

    def _get_role_group_metrics(self, pred_docs, ref_docs):
        """Role accuracy per role group, RolePER, RoleLOC and RoleNUM."""
        counts = defaultdict(lambda: {"correct": 0, "matched": 0, "total": 0})

        for _, role_group, gold_role, predicted_role in self._iter_role_outcomes(pred_docs, ref_docs):
            counts[role_group]["total"] += 1
            if predicted_role is None:
                continue
            counts[role_group]["matched"] += 1
            if predicted_role == gold_role:
                counts[role_group]["correct"] += 1

        return {group: self._role_accuracies(c) for group, c in sorted(counts.items())}

    def _get_category_role_metrics(self, pred_docs, ref_docs):
        """Role accuracy per entity type and gold role value."""
        counts = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "matched": 0, "total": 0}))

        for entity_type, _, gold_role, predicted_role in self._iter_role_outcomes(pred_docs, ref_docs):
            counts[entity_type][gold_role]["total"] += 1
            if predicted_role is None:
                continue
            counts[entity_type][gold_role]["matched"] += 1
            if predicted_role == gold_role:
                counts[entity_type][gold_role]["correct"] += 1

        return {
            entity_type: {role: self._role_accuracies(c) for role, c in sorted(roles.items())}
            for entity_type, roles in sorted(counts.items())
        }

    def _build_role_confusion_matrix(self, pred_docs, ref_docs):
        """Gold role against predicted role, over matched entities only."""
        confusion = defaultdict(lambda: defaultdict(int))

        for _, _, gold_role, predicted_role in self._iter_role_outcomes(pred_docs, ref_docs):
            if predicted_role is None:
                continue
            confusion[gold_role][predicted_role] += 1

        return confusion

    def _get_role_confusion_patterns(self, pred_docs, ref_docs, top_n=20):
        """Most frequent gold role to predicted role mismatches, over matched entities only."""
        confusion_patterns = defaultdict(int)

        for _, _, gold_role, predicted_role in self._iter_role_outcomes(pred_docs, ref_docs):
            if predicted_role is None or predicted_role == gold_role:
                continue
            confusion_patterns[(gold_role, predicted_role)] += 1

        rows = []
        for (gold_role, pred_role), count in sorted(confusion_patterns.items(), key=lambda x: -x[1])[:top_n]:
            rows.append({
                "Reference": gold_role,
                "Prediction": pred_role,
                "Count": count,
                "Error Type": "Wrong Detailed Type",
            })

        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Reference", "Prediction", "Count", "Error Type"])


    def compute_metrics(self, system_name, prediction_idx=0):
        """
        Compute metrics at both entity-level and token-level.
        MICRO-AVERAGE: aggregates all tokens and entities from all documents before computing metrics.
        """
        system = self.predictions[system_name]
        pred_content = system["Predictions"][prediction_idx]["Content"]

        pred_annotations_list = pred_content

        # Ensure we have the same number of predictions as references
        if len(pred_annotations_list) != self.num_documents:
            print(
                f"Warning: {len(pred_annotations_list)} predictions vs {self.num_documents} references"
            )
            while len(pred_annotations_list) < self.num_documents:
                pred_annotations_list.append([])
            pred_annotations_list = pred_annotations_list[: self.num_documents]

        all_y_true_multilabel = []
        all_y_pred_multilabel = []

        for pred_annotations, ref_text, ref_annotations, ref_bio in zip(
            pred_annotations_list,
            self.reference_texts,
            self.reference_annotations_list,
            self.reference_bio_multilabel_list,
        ):
            # Convert predictions to BIO
            pred_bio_multilabel = self._annotations_to_bio(pred_annotations, ref_text)

            # Flatten to get all token label sets for this document
            y_true_multilabel = self._flatten_labels([ref_bio])
            y_pred_multilabel = self._flatten_labels([pred_bio_multilabel])

            # Accumulate across all documents
            all_y_true_multilabel.extend(y_true_multilabel)
            all_y_pred_multilabel.extend(y_pred_multilabel)

        # Check if reference is empty (only O labels)
        has_real_labels = any(label != "O" for labels in all_y_true_multilabel for label in labels)

        if not has_real_labels:
            return {
                "token_precision": 0.0,
                "token_recall": 0.0,
                "token_f1": 0.0,
                "token_precision_per_label": {},
                "token_recall_per_label": {},
                "token_f1_per_label": {},
                "token_support_per_label": {},
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "precision_per_type": {},
                "recall_per_type": {},
                "f1_per_type": {},
                "support_per_type": {},
                "y_true": ["O"] * len(all_y_true_multilabel),
                "y_pred": ["O"] * len(all_y_pred_multilabel),
                "y_true_multilabel": all_y_true_multilabel,
                "y_pred_multilabel": all_y_pred_multilabel,
                "y_true_bin": np.array([]),
                "y_pred_bin": np.array([]),
                "accuracy": 0.0,
                "doc_accuracy": 0.0,
            }

        # Binarize for multilabel metrics (token-level)
        y_true_bin = self.mlb.transform(all_y_true_multilabel)
        y_pred_bin = self.mlb.transform(all_y_pred_multilabel)

        # Token-level metrics per label (excluding O)
        token_labels = [label for label in self.all_labels if label != "O"]
        token_label_indices = [self.all_labels.index(label) for label in token_labels]

        # Extract columns for non-O labels
        y_true_bin_no_o = y_true_bin[:, token_label_indices]
        y_pred_bin_no_o = y_pred_bin[:, token_label_indices]

        # Compute per-label metrics (micro-average across all documents)
        token_prfs = precision_recall_fscore_support(
            y_true_bin_no_o, y_pred_bin_no_o, average=None, zero_division=0
        )

        token_precision_per_label = {}
        token_recall_per_label = {}
        token_f1_per_label = {}
        token_support_per_label = {}

        for i, label in enumerate(token_labels):
            token_precision_per_label[label] = token_prfs[0][i]
            token_recall_per_label[label] = token_prfs[1][i]
            token_f1_per_label[label] = token_prfs[2][i]
            token_support_per_label[label] = int(token_prfs[3][i])

        # Token-level micro average (computed on all documents combined)
        token_metrics = precision_recall_fscore_support(
            y_true_bin_no_o, y_pred_bin_no_o, average="micro", zero_division=0
        )

        # Entity-level metrics, matched per document
        entity_metrics = self._compute_entity_level_metrics(
            pred_annotations_list, self.reference_annotations_list
        )

        # Document-level metrics
        document_metrics = self.evaluate_document_level(system_name, prediction_idx)

        # Compute accuracy
        total_labels_ref = sum(len(labels) for labels in all_y_true_multilabel)
        correct_labels = sum(
            len(set(true_labels) & set(pred_labels))
            for true_labels, pred_labels in zip(all_y_true_multilabel, all_y_pred_multilabel)
        )

        accuracy = correct_labels / total_labels_ref if total_labels_ref > 0 else 0.0

        metrics_entities = {
            "token_precision": token_metrics[0],
            "token_recall": token_metrics[1],
            "token_f1": token_metrics[2],
            "token_precision_per_label": token_precision_per_label,
            "token_recall_per_label": token_recall_per_label,
            "token_f1_per_label": token_f1_per_label,
            "token_support_per_label": token_support_per_label,
            "precision": entity_metrics["precision"],
            "recall": entity_metrics["recall"],
            "f1": entity_metrics["f1"],
            "precision_per_type": entity_metrics["precision_per_type"],
            "recall_per_type": entity_metrics["recall_per_type"],
            "f1_per_type": entity_metrics["f1_per_type"],
            "support_per_type": entity_metrics["support_per_type"],
            "y_true_multilabel": all_y_true_multilabel,
            "y_pred_multilabel": all_y_pred_multilabel,
            "y_true_bin": y_true_bin,
            "y_pred_bin": y_pred_bin,
            "accuracy": accuracy,
            "doc_accuracy": document_metrics["accuracy"],
        }

        metrics_roles = None

        if self.reference_has_roles and self.predictions_have_roles:
            # Roles are matched per document too
            ref_docs = self.reference_annotations_list
            metrics_roles = self._compute_role_metrics(pred_annotations_list, ref_docs)
            metrics_roles["has_predictions"] = True

            metrics_roles["by_role_group"] = self._get_role_group_metrics(pred_annotations_list, ref_docs)
            metrics_roles["by_role_type"] = self._get_role_type_metrics(pred_annotations_list, ref_docs)
            metrics_roles["by_category_role"] = self._get_category_role_metrics(pred_annotations_list, ref_docs)
            metrics_roles["confusion_matrix"] = self._build_role_confusion_matrix(pred_annotations_list, ref_docs)
            metrics_roles["confusion_patterns_df"] = self._get_role_confusion_patterns(
                pred_annotations_list, ref_docs, top_n=20
            )
        else:
            metrics_roles = {
                "has_predictions": False,
                "accuracy_role_entities": 0.0,
                "accuracy_role_total": 0.0,
                "matched": 0,
                "support": 0,
                "by_role_group": {},
                "by_role_type": {},
                "by_category_role": {},
                "confusion_matrix": {},
                "confusion_patterns_df": pd.DataFrame(columns=["Reference", "Prediction", "Count", "Error Type"]),
            }
        return {
            "entities": metrics_entities,
            "roles": metrics_roles,
        }


    def _compute_entity_level_metrics(self, pred_docs, ref_docs):
        """Entity-level metrics using character overlap (micro average).
        Offsets are per document, so entities are only matched within their own document."""
        tp_by_type, fp_by_type, fn_by_type = defaultdict(int), defaultdict(int), defaultdict(int)
        support_by_type = defaultdict(int)

        for pred_annotations, ref_annotations in zip(pred_docs, ref_docs):
            ref_by_type = defaultdict(list)
            pred_by_type = defaultdict(list)

            for ann in ref_annotations:
                ref_by_type[ann["label"]].append((ann["begin"], ann["end"]))

            for ann in pred_annotations:
                pred_by_type[ann["label"]].append((ann["begin"], ann["end"]))

            for entity_type in set(ref_by_type.keys()) | set(pred_by_type.keys()):
                ref_spans = ref_by_type.get(entity_type, [])
                pred_spans = pred_by_type.get(entity_type, [])

                matched_ref = set()
                matched_pred = set()

                for pred_idx, pred_span in enumerate(pred_spans):
                    pred_start, pred_end = pred_span
                    best_dice = 0
                    best_ref_idx = None

                    for ref_idx, ref_span in enumerate(ref_spans):
                        if ref_idx in matched_ref:
                            continue

                        ref_start, ref_end = ref_span
                        dice = self._calculate_char_dice(ref_start, ref_end, pred_start, pred_end)

                        if dice > best_dice:
                            best_dice = dice
                            best_ref_idx = ref_idx

                    if best_dice >= self.threshold and best_ref_idx is not None:
                        matched_pred.add(pred_idx)
                        matched_ref.add(best_ref_idx)

                tp_by_type[entity_type] += len(matched_ref)
                fp_by_type[entity_type] += len(pred_spans) - len(matched_pred)
                fn_by_type[entity_type] += len(ref_spans) - len(matched_ref)
                support_by_type[entity_type] += len(ref_spans)

        metrics_per_type = {}
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for entity_type in support_by_type.keys() | tp_by_type.keys() | fp_by_type.keys():
            tp, fp, fn = tp_by_type[entity_type], fp_by_type[entity_type], fn_by_type[entity_type]

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            metrics_per_type[entity_type] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support_by_type[entity_type],
            }

            total_tp += tp
            total_fp += fp
            total_fn += fn

        # Micro average
        if (total_tp + total_fp) > 0:
            precision = total_tp / (total_tp + total_fp)
        else:
            precision = 0.0

        if (total_tp + total_fn) > 0:
            recall = total_tp / (total_tp + total_fn)
        else:
            recall = 0.0

        if (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "precision_per_type": {t: m["precision"] for t, m in metrics_per_type.items()},
            "recall_per_type": {t: m["recall"] for t, m in metrics_per_type.items()},
            "f1_per_type": {t: m["f1"] for t, m in metrics_per_type.items()},
            "support_per_type": {t: m["support"] for t, m in metrics_per_type.items()},
        }


    def plot_confusion_matrix(self, system_name, metrics):
        """Generate a multilabel confusion matrix at token-level."""
        n_labels = len(self.all_labels)
        cm = np.zeros((n_labels, n_labels), dtype=int)

        y_true_bin = metrics["y_true_bin"]
        y_pred_bin = metrics["y_pred_bin"]

        for true_vec, pred_vec in zip(y_true_bin, y_pred_bin):
            for i in range(n_labels):
                if true_vec[i] == 1:
                    for j in range(n_labels):
                        if pred_vec[j] == 1:
                            cm[i, j] += 1

                    if np.sum(pred_vec) == 0:
                        o_idx = self.all_labels.index("O")
                        cm[i, o_idx] += 1

        fig = plt.figure(figsize=(20, 11))

        cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)

        annot_array = np.zeros_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                value = int(cm[i, j])
                annot_array[i, j] = str(value)

        ax = plt.gca()

        sns.heatmap(
            cm_norm,
            annot=annot_array,
            fmt="",
            cmap="Blues",
            xticklabels=self.all_labels,
            yticklabels=self.all_labels,
            cbar_kws={"label": ""},
            vmin=0,
            vmax=1,
            linewidths=0.5,
            linecolor="white",
            ax=ax,
        )

        plt.title(
            "Token level", fontsize=16, pad=20
        )
        plt.ylabel("Reference", fontsize=12)
        plt.xlabel("Prediction", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        return fig


    def plot_metrics_per_class(self, system_name, metrics):
        """Plot metrics per entity type at entity-level.

        Schema types absent from this split are shown as a hatched placeholder bar.
        """
        entity_types = self._entity_type_inventory(metrics["precision_per_type"].keys())

        x = np.arange(len(entity_types))
        width = 0.25

        fig, ax = plt.subplots(figsize=(16, 8))

        eligible_x, precision_vals, recall_vals, f1_vals = [], [], [], []
        excluded_x = []

        for i, entity_type in enumerate(entity_types):
            if entity_type in metrics["precision_per_type"]:
                eligible_x.append(i)
                precision_vals.append(metrics["precision_per_type"][entity_type])
                recall_vals.append(metrics["recall_per_type"][entity_type])
                f1_vals.append(metrics["f1_per_type"][entity_type])
            else:
                excluded_x.append(i)

        eligible_x = np.array(eligible_x)
        if len(eligible_x):
            ax.bar(eligible_x - width, precision_vals, width, label="Precision", alpha=0.8)#, color="#4C72B0") 
            ax.bar(eligible_x, recall_vals, width, label="Recall", alpha=0.8)#, color="#DD8452")
            ax.bar(eligible_x + width, f1_vals, width, label="F1-Score", alpha=0.8)#, color="#55A868")

        if excluded_x:
            ax.bar(
                excluded_x, [1.0] * len(excluded_x), width * 3, color="lightgray",
                hatch="//", edgecolor="gray", alpha=0.5,
                label="Not in this evaluation set",
            )

        ax.set_xlabel("Category", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Per-Category Metrics (entity level)", fontsize=14, pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(entity_types, rotation=45, ha="right")
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim([0, 1.1])

        plt.tight_layout()

        return fig


    def plot_token_metrics_per_class(self, system_name, metrics):
        """Plot metrics per token label at token-level.

        Schema labels absent from this split are shown as a hatched placeholder bar.
        """
        token_labels = self._token_label_inventory(metrics["token_precision_per_label"].keys())

        x = np.arange(len(token_labels))
        width = 0.25

        fig, ax = plt.subplots(figsize=(16, 8))

        eligible_x, precision_vals, recall_vals, f1_vals = [], [], [], []
        excluded_x = []

        for i, label in enumerate(token_labels):
            if label in metrics["token_precision_per_label"]:
                eligible_x.append(i)
                precision_vals.append(metrics["token_precision_per_label"][label])
                recall_vals.append(metrics["token_recall_per_label"][label])
                f1_vals.append(metrics["token_f1_per_label"][label])
            else:
                excluded_x.append(i)

        eligible_x = np.array(eligible_x)
        if len(eligible_x):
            ax.bar(eligible_x - width, precision_vals, width, label="Precision", alpha=0.8)#, color="#4C72B0")
            ax.bar(eligible_x, recall_vals, width, label="Recall", alpha=0.8)#, color="#DD8452")
            ax.bar(eligible_x + width, f1_vals, width, label="F1-Score", alpha=0.8)#, color="#55A868")

        if excluded_x:
            ax.bar(
                excluded_x, [1.0] * len(excluded_x), width * 3, color="lightgray",
                hatch="//", edgecolor="gray", alpha=0.5,
                label="Not in this evaluation set",
            )

        ax.set_xlabel("Token Label", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Per-Label Metrics (token level)", fontsize=14, pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(token_labels, rotation=45, ha="right")
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim([0, 1.1])

        plt.tight_layout()

        return fig


    def plot_roc_curves(self, system_name, metrics):
        """Generate multilabel ROC curves at token-level"""
        y_true_bin = metrics["y_true_bin"]
        y_pred_bin = metrics["y_pred_bin"]

        fig, ax = plt.subplots(figsize=(16, 13))

        # For each label, compute ROC curve
        for i, label in enumerate(self.all_labels):
            # Extract binary vectors for this label
            y_true_label = y_true_bin[:, i]
            y_pred_label = y_pred_bin[:, i]

            # Compute ROC curve
            fpr, tpr, _ = roc_curve(y_true_label, y_pred_label)
            roc_auc = auc(fpr, tpr)

            ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc:.2f})", linewidth=2)

        ax.plot([0, 1], [0, 1], "k--", label="Random", linewidth=2)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(f"ROC Curves (Token-Level, Multilabel) - {system_name}", fontsize=14, pad=20)
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=11)
        ax.grid(alpha=0.3)

        plt.tight_layout()

        return fig


    def get_token_ranking(self, metrics):
        """Get token ranking by F1-score at token-level.

        MACRO AVG / WEIGHTED AVG / MICRO AVG rows are appended, computed over the labels
        this split actually measured. Schema labels absent from the split are listed as
        excluded (no numbers) and left out of the averages: their score is undefined, not
        zero.
        """
        token_labels = sorted(metrics["token_precision_per_label"].keys())

        ranking = []
        for label in self._token_label_inventory(token_labels):
            if label not in metrics["token_precision_per_label"]:
                ranking.append((label, {"excluded": True}))
            else:
                ranking.append((label, {
                    "precision": metrics["token_precision_per_label"][label],
                    "recall": metrics["token_recall_per_label"][label],
                    "f1": metrics["token_f1_per_label"][label],
                    "support": metrics["token_support_per_label"][label],
                }))

        ranking.sort(key=lambda x: -1 if x[1].get("excluded") else x[1]["f1"], reverse=True)

        total_support = int(sum(metrics["token_support_per_label"].values()))
        if token_labels:
            macro_precision = float(np.mean([metrics["token_precision_per_label"][l] for l in token_labels]))
            macro_recall = float(np.mean([metrics["token_recall_per_label"][l] for l in token_labels]))
            macro_f1 = float(np.mean([metrics["token_f1_per_label"][l] for l in token_labels]))
        else:
            macro_precision = macro_recall = macro_f1 = 0.0

        if total_support > 0 and token_labels:
            weighted_precision = float(sum(
                metrics["token_precision_per_label"][l] * metrics["token_support_per_label"][l] for l in token_labels
            ) / total_support)
            weighted_recall = float(sum(
                metrics["token_recall_per_label"][l] * metrics["token_support_per_label"][l] for l in token_labels
            ) / total_support)
            weighted_f1 = float(sum(
                metrics["token_f1_per_label"][l] * metrics["token_support_per_label"][l] for l in token_labels
            ) / total_support)
        else:
            weighted_precision = weighted_recall = weighted_f1 = 0.0

        ranking.append(("MACRO AVG", {
            "precision": macro_precision, "recall": macro_recall, "f1": macro_f1,
            "support": total_support, "aggregate": True,
        }))
        ranking.append(("WEIGHTED AVG", {
            "precision": weighted_precision, "recall": weighted_recall, "f1": weighted_f1,
            "support": total_support, "aggregate": True,
        }))
        ranking.append(("MICRO AVG", {
            "precision": metrics["token_precision"], "recall": metrics["token_recall"], "f1": metrics["token_f1"],
            "support": total_support, "aggregate": True,
        }))

        return ranking


    def get_entity_ranking(self, metrics):
        """Get entity ranking by F1-score at entity-level.

        MACRO AVG / WEIGHTED AVG / MICRO AVG rows are appended, computed over the types
        this split actually measured. Schema types absent from the split are listed as
        excluded (no numbers) and left out of the averages: their score is undefined, not
        zero.
        """
        entity_types = sorted(metrics["precision_per_type"].keys())

        ranking = []
        for entity_type in self._entity_type_inventory(entity_types):
            if entity_type not in metrics["precision_per_type"]:
                ranking.append((entity_type, {"excluded": True}))
            else:
                ranking.append((entity_type, {
                    "precision": metrics["precision_per_type"][entity_type],
                    "recall": metrics["recall_per_type"][entity_type],
                    "f1": metrics["f1_per_type"][entity_type],
                    "support": metrics["support_per_type"][entity_type],
                }))

        ranking.sort(key=lambda x: -1 if x[1].get("excluded") else x[1]["f1"], reverse=True)

        total_support = int(sum(metrics["support_per_type"].values()))
        if entity_types:
            macro_precision = float(np.mean([metrics["precision_per_type"][t] for t in entity_types]))
            macro_recall = float(np.mean([metrics["recall_per_type"][t] for t in entity_types]))
            macro_f1 = float(np.mean([metrics["f1_per_type"][t] for t in entity_types]))
        else:
            macro_precision = macro_recall = macro_f1 = 0.0

        if total_support > 0 and entity_types:
            weighted_precision = float(sum(
                metrics["precision_per_type"][t] * metrics["support_per_type"][t] for t in entity_types
            ) / total_support)
            weighted_recall = float(sum(
                metrics["recall_per_type"][t] * metrics["support_per_type"][t] for t in entity_types
            ) / total_support)
            weighted_f1 = float(sum(
                metrics["f1_per_type"][t] * metrics["support_per_type"][t] for t in entity_types
            ) / total_support)
        else:
            weighted_precision = weighted_recall = weighted_f1 = 0.0

        ranking.append(("MACRO AVG", {
            "precision": macro_precision, "recall": macro_recall, "f1": macro_f1,
            "support": total_support, "aggregate": True,
        }))
        ranking.append(("WEIGHTED AVG", {
            "precision": weighted_precision, "recall": weighted_recall, "f1": weighted_f1,
            "support": total_support, "aggregate": True,
        }))
        ranking.append(("MICRO AVG", {
            "precision": metrics["precision"], "recall": metrics["recall"], "f1": metrics["f1"],
            "support": total_support, "aggregate": True,
        }))

        return ranking


    def build_entity_confusion_matrix(self, system_name, prediction_idx=0):
        """Build an entity-level confusion matrix figure from evaluator data."""
        types = sorted(self.entity_types)
        labels = types + ["O"]
        idx = {lab: i for i, lab in enumerate(labels)}
        cm = np.zeros((len(labels), len(labels)), dtype=int)

        system = self.predictions[system_name]
        pred_list = system["Predictions"][prediction_idx]["Content"]

        for pred_annotations, ref_annotations in zip(pred_list, self.reference_annotations_list):
            matched_pred = set()
            for ref_ann in ref_annotations:
                rstart, rend = ref_ann["begin"], ref_ann["end"]
                rlabel = ref_ann["label"]
                best_dice = 0.0
                best_pred_idx = None
                for p_idx, p_ann in enumerate(pred_annotations):
                    if p_idx in matched_pred:
                        continue
                    pstart, pend = p_ann["begin"], p_ann["end"]
                    dice = self._calculate_char_dice(rstart, rend, pstart, pend)
                    if dice > best_dice:
                        best_dice = dice
                        best_pred_idx = p_idx

                if best_dice >= self.threshold and best_pred_idx is not None:
                    plabel = pred_annotations[best_pred_idx]["label"]
                    matched_pred.add(best_pred_idx)
                else:
                    plabel = "O"

                cm[idx[rlabel], idx[plabel]] += 1

            for p_idx, p_ann in enumerate(pred_annotations):
                if p_idx in matched_pred:
                    continue
                plabel = p_ann["label"]
                cm[idx["O"], idx[plabel]] += 1

        fig = plt.figure(figsize=(16, 10))
        cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)
        annot_array = cm.astype(object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot_array[i, j] = str(int(cm[i, j]))

        ax = plt.gca()

        sns.heatmap(
            cm_norm,
            annot=annot_array,
            fmt="",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={"label": ""},
            vmin=0,
            vmax=1,
            linewidths=0.5,
            linecolor="white",
            ax=ax,
        )

        plt.title("Entity level", fontsize=16, pad=20)
        plt.ylabel("Reference", fontsize=12)
        plt.xlabel("Prediction", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        return fig


    def build_entity_roc_curves(self, system_name, prediction_idx=0):
        """Build ROC curves at entity-level from evaluator data"""
        system = self.predictions[system_name]
        pred_list = system["Predictions"][prediction_idx]["Content"]

        samples = []
        for pred_annotations, ref_annotations in zip(pred_list, self.reference_annotations_list):
            matched_pred = set()
            for ref_ann in ref_annotations:
                rstart, rend = ref_ann["begin"], ref_ann["end"]
                rlabel = ref_ann["label"]
                best_dice = 0.0
                best_pred_idx = None
                for p_idx, p_ann in enumerate(pred_annotations):
                    if p_idx in matched_pred:
                        continue
                    pstart, pend = p_ann["begin"], p_ann["end"]
                    dice = self._calculate_char_dice(rstart, rend, pstart, pend)
                    if dice > best_dice:
                        best_dice = dice
                        best_pred_idx = p_idx

                if best_dice >= self.threshold and best_pred_idx is not None:
                    plabel = pred_annotations[best_pred_idx]["label"]
                    matched_pred.add(best_pred_idx)
                else:
                    plabel = "O"

                samples.append((rlabel, plabel))

            for p_idx, p_ann in enumerate(pred_annotations):
                if p_idx in matched_pred:
                    continue
                samples.append(("O", p_ann["label"]))

        types = sorted(self.entity_types)
        labels = types + ["O"]

        fig, ax = plt.subplots(figsize=(12, 10))
        for lab in labels:
            y_true = np.array([1 if t == lab else 0 for t, p in samples])
            y_pred = np.array([1 if p == lab else 0 for t, p in samples])
            if y_true.sum() + y_pred.sum() == 0:
                continue
            try:
                fpr, tpr, _ = roc_curve(y_true, y_pred)
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"{lab} (AUC = {roc_auc:.2f})")
            except Exception:
                continue

        ax.plot([0, 1], [0, 1], "k--", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves (Entity-Level) - {system_name}")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        return fig


    def get_entity_confusion_patterns_df(self, system_name, prediction_idx=0, top_n=20):
        """Return a DataFrame of entity-level confusion patterns."""
        system = self.predictions[system_name]
        pred_list = system["Predictions"][prediction_idx]["Content"]

        counts = defaultdict(int)

        for pred_annotations, ref_annotations in zip(pred_list, self.reference_annotations_list):
            matched_pred = set()
            for ref_ann in ref_annotations:
                rstart, rend = ref_ann["begin"], ref_ann["end"]
                rlabel = ref_ann["label"]
                best_dice = 0.0
                best_pred_idx = None
                for p_idx, p_ann in enumerate(pred_annotations):
                    if p_idx in matched_pred:
                        continue
                    dice = self._calculate_char_dice(rstart, rend, p_ann["begin"], p_ann["end"])
                    if dice > best_dice:
                        best_dice = dice
                        best_pred_idx = p_idx

                if best_dice >= self.threshold and best_pred_idx is not None:
                    plabel = pred_annotations[best_pred_idx]["label"]
                    matched_pred.add(best_pred_idx)
                else:
                    plabel = "O"

                if rlabel != plabel:
                    counts[(rlabel, plabel)] += 1

            for p_idx, p_ann in enumerate(pred_annotations):
                if p_idx in matched_pred:
                    continue
                counts[("O", p_ann["label"])] += 1

        rows = []
        for (true_label, predicted_label), count in counts.items():
            if predicted_label == "O":
                error_type = "Missed Entity"
            elif true_label == "O":
                error_type = "False Positive"
            else:
                error_type = "Wrong Category"

            rows.append(
                {
                    "Reference": true_label,
                    "Prediction": predicted_label,
                    "Count": count,
                    "Error Type": error_type,
                }
            )

        confusion_df = pd.DataFrame(rows)
        if not confusion_df.empty:
            confusion_df = confusion_df.sort_values("Count", ascending=False).reset_index(drop=True)

        return confusion_df.head(top_n)


    def get_confusion_patterns_df(self, system_name, prediction_idx=0, top_n=20):
        """Get confusion patterns at token-level (aggregated across all documents)."""
        system = self.predictions[system_name]
        pred_content = system["Predictions"][prediction_idx]["Content"]

        pred_annotations_list = pred_content

        confusion_counts = defaultdict(int)

        # Aggregate confusion patterns across all documents
        for pred_annotations, ref_text, ref_bio in zip(
            pred_annotations_list, self.reference_texts, self.reference_bio_multilabel_list
        ):
            pred_bio = self._annotations_to_bio(pred_annotations, ref_text)

            for true_labels, pred_labels in zip(ref_bio, pred_bio):
                # Convert to strings for comparison
                true_str = ", ".join(sorted(true_labels))
                pred_str = ", ".join(sorted(pred_labels))

                if true_str != pred_str:
                    confusion_counts[(true_str, pred_str)] += 1

        confusion_data = []

        for (true_label, pred_label), count in confusion_counts.items():
            # Determine error type
            if pred_label == "O":
                error_type = "Missed Token"
            elif true_label == "O":
                error_type = "False Positive"
            else:
                error_type = "Wrong Label"

            confusion_data.append(
                {
                    "Reference": true_label,
                    "Prediction": pred_label,
                    "Count": count,
                    "Error Type": error_type,
                }
            )

        confusion_df = pd.DataFrame(confusion_data)

        if not confusion_df.empty:
            confusion_df = confusion_df.sort_values("Count", ascending=False).reset_index(drop=True)

        return confusion_df.head(top_n)


    def evaluate_document_level(self, system_name, prediction_idx=0):
        """Document-level evaluation"""
        system = self.predictions[system_name]
        pred_content = system["Predictions"][prediction_idx]["Content"]

        pred_annotations_list = pred_content

        def extract_entities_with_spans(annotations):
            entities_by_type = defaultdict(list)
            for ann in annotations:
                entities_by_type[ann["label"]].append((ann["begin"], ann["end"]))
            return entities_by_type

        # Define sensitive entity types (only these are checked at document level)
        # By default, all entity types are considered sensitive
        sensitive_types = set(self.target_entities)

        # Count perfect vs imperfect documents
        perfect_docs = 0
        imperfect_docs = 0
        all_sensitive_types = set()

        for doc_idx, (pred_annotations, ref_annotations) in enumerate(
            zip(pred_annotations_list, self.reference_annotations_list)
        ):
            ref_entities = extract_entities_with_spans(ref_annotations)
            pred_entities = extract_entities_with_spans(pred_annotations)

            # Only consider sensitive types present in this document
            doc_sensitive_types = set(ref_entities.keys()) | set(pred_entities.keys())
            doc_sensitive_types = doc_sensitive_types & sensitive_types  # Intersection
            all_sensitive_types.update(doc_sensitive_types)

            # Check if this document is perfectly predicted (for sensitive types only)
            doc_perfect = True

            for entity_type in doc_sensitive_types:
                ref_spans = ref_entities.get(entity_type, [])
                pred_spans = pred_entities.get(entity_type, [])

                # Match entities using overlap threshold
                matched_ref = set()
                matched_pred = set()

                for pred_idx, pred_span in enumerate(pred_spans):
                    pred_start, pred_end = pred_span
                    best_dice = 0
                    best_ref_idx = None

                    for ref_idx, ref_span in enumerate(ref_spans):
                        if ref_idx in matched_ref:
                            continue

                        ref_start, ref_end = ref_span
                        dice = self._calculate_char_dice(ref_start, ref_end, pred_start, pred_end)

                        if dice > best_dice:
                            best_dice = dice
                            best_ref_idx = ref_idx

                    if best_dice >= self.threshold and best_ref_idx is not None:
                        matched_pred.add(pred_idx)
                        matched_ref.add(best_ref_idx)

                # Check if all entities of this sensitive type are perfectly matched
                all_ref_matched = len(matched_ref) == len(ref_spans)
                no_extra_pred = len(matched_pred) == len(pred_spans)

                if not (all_ref_matched and no_extra_pred):
                    doc_perfect = False
                    break  # Document fails, no need to check other types

            # Count documents. A document with no sensitive-type entities at all (gold or
            # predicted) trivially has doc_perfect == True (the loop above never ran), and
            # correctly counts as perfect: nothing was there to find, and nothing was
            # hallucinated. Previously this required entity_count != 0, which instead forced
            # every such document into imperfect_docs even when the system correctly predicted
            # nothing.
            if doc_perfect:
                perfect_docs += 1
            else:
                imperfect_docs += 1

        # Document-level metric: proportion of perfectly-predicted documents
        accuracy = perfect_docs / self.num_documents if self.num_documents > 0 else 0.0

        return {
            "accuracy": accuracy,
            "entity_types_evaluated": list(all_sensitive_types),
            "total_documents": self.num_documents,
            "perfect_documents": perfect_docs,
            "imperfect_documents": imperfect_docs,
        }


    # def get_multi_level_metrics_df(self, system_name, metrics, prediction_idx=0):
    #     """Get a DataFrame with metrics at the 3 granularity levels"""
    #     doc_metrics = self.evaluate_document_level(system_name, prediction_idx)
    #
    #     df_data = [
    #         {
    #             "Level": "Token",
    #             "Precision": metrics["token_precision"],
    #             "Recall": metrics["token_recall"],
    #             "F1-Score": metrics["token_f1"],
    #         },
    #         {
    #             "Level": "Entity",
    #             "Precision": metrics["precision"],
    #             "Recall": metrics["recall"],
    #             "F1-Score": metrics["f1"],
    #         },
    #         {
    #             "Level": "Document",
    #             "Precision": doc_metrics["precision"],
    #             "Recall": doc_metrics["recall"],
    #             "F1-Score": doc_metrics["f1"],
    #         },
    #     ]
    #
    #     return pd.DataFrame(df_data)

    def plot_role_metrics_per_class(self, system_name, prediction_idx=0):
        """Plot role accuracy over the matched entities, per entity type and role.

        Every entity type the schema gives a role to is shown, with one bar per role
        value that type can carry. A role this split never contains for its
        entity type is shown as a hatched placeholder bar instead of a real accuracy.
        """
        predictions = self._predictions_per_document(system_name, prediction_idx)
        references = self.reference_annotations_list
        category_role_metrics = self._get_category_role_metrics(predictions, references)

        # The schema's pairing of entity type to role group, so a type absent from this
        # split still lands under its own group on the axis.
        role_group_of = {}
        for role_group, types in get_role_entity_mapping().items():
            for entity_type in types:
                role_group_of[entity_type] = role_group
        for entity_type, role_group, _, _ in self._iter_role_outcomes(predictions, references):
            role_group_of.setdefault(entity_type, role_group)

        roles_of_type = {
            entity_type: sorted(get_valid_role_values().get(role_group, ()))
            for entity_type, role_group in role_group_of.items()
        }
        for entity_type, roles in category_role_metrics.items():
            for role in roles:
                if role not in roles_of_type.setdefault(entity_type, []):
                    roles_of_type[entity_type].append(role)
            roles_of_type[entity_type] = sorted(roles_of_type[entity_type])

        # Entity types are ordered by role group so each group occupies one contiguous
        # stretch of the axis and can be labelled with a single span underneath.
        group_order = [g for g in get_role_entity_mapping() if g in set(role_group_of.values())]
        entity_types = sorted(
            set(category_role_metrics) | set(roles_of_type),
            key=lambda t: (group_order.index(role_group_of[t]) if t in role_group_of else len(group_order), t),
        )
        role_values = sorted(
            {role for roles in roles_of_type.values() for role in roles}
            | {role for roles in category_role_metrics.values() for role in roles}
        )

        if not entity_types or not role_values:
            fig, ax = plt.subplots(figsize=(16, 8))
            ax.text(0.5, 0.5, "No detailed type to show", ha="center", va="center", fontsize=14)
            ax.axis("off")
            plt.tight_layout()
            return fig

        role_colors = {
            "PATIENT": "#2196F3",
            "CARER": "#FF9800",
            "HOSPITAL": "#9C27B0",
            "OTHER": "#8BC34A",
            "IEP": "#2196F3",
            "INS": "#FF9800",
            "NIA": "#9C27B0",
            "NIPOUIPP": "#8BC34A",
            "NIR": "#00897B",
            "NSS": "#C2185B",
        }
        # Values without a fixed colour (German) take one from their position in their category
        palette = ["#2196F3", "#FF9800", "#9C27B0", "#8BC34A", "#00897B", "#C2185B", "#795548", "#607D8B"]

        # Each entity type gets the same width of axis, split between its own roles, so
        # a type with three roles is not spaced out as if it had all of them.
        width = 0.8 / max(len(roles) for roles in roles_of_type.values())

        # Entity type names sit side by side under the axis, so the figure grows with
        # the number of types rather than letting the longest names run into each other.
        # `extra` is the room that names longer than 8 characters need under the axis.
        extra = 0.0225 * max(0, max(len(role) for role in role_values) - 8)
        fig, ax = plt.subplots(figsize=(max(16, 2.0 * len(entity_types)), 8 * (1 + extra)))

        excluded_x = []
        tick_positions = []
        tick_labels = []

        for i, entity_type in enumerate(entity_types):
            roles = category_role_metrics.get(entity_type, {})
            own_roles = roles_of_type.get(entity_type) or sorted(roles)
            for role_pos, role in enumerate(own_roles):
                data = roles.get(role)
                position = i + (role_pos - (len(own_roles) - 1) / 2) * width
                tick_positions.append(position)
                tick_labels.append(role)
                if data is None:
                    excluded_x.append(position)
                else:
                    color = role_colors.get(role, palette[role_pos % len(palette)])
                    ax.bar(position, data["accuracy_role_entities"], width, color=color)

        if excluded_x:
            ax.bar(
                excluded_x, [1.0] * len(excluded_x), width, color="lightgray",
                hatch="//", edgecolor="gray", alpha=0.5,
                label="Not in this evaluation set",
            )

        ax.set_ylabel("Detailed Type Accuracy", fontsize=12)
        ax.set_title("Detailed Type Accuracy per Category", fontsize=14, pad=20)
        ax.set_xlim(-0.5, len(entity_types) - 0.5)
        ax.set_ylim([0, 1.1])
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=9)

        # Entity type sits under its group of role bars, separated from the next group.
        axis_coords = ax.get_xaxis_transform()
        for i, entity_type in enumerate(entity_types):
            ax.text(
                i, -0.30 - extra, entity_type, transform=axis_coords,
                ha="center", va="top", fontsize=9, fontweight="bold",
            )
        for i in range(len(entity_types) - 1):
            ax.axvline(
                i + 0.5, ymin=-0.46 - extra, ymax=1.0,
                color="#cccccc", linewidth=0.8, clip_on=False,
            )

        # Role group spans its entity types, one tier further from the plot.
        group_bounds = {}
        for i, entity_type in enumerate(entity_types):
            group = role_group_of.get(entity_type)
            if group is None:
                continue
            lo, hi = group_bounds.get(group, (i, i))
            group_bounds[group] = (min(lo, i), max(hi, i))
        # No second tier when the groups are the entity types themselves
        if all(group == entity_types[lo] for group, (lo, _) in group_bounds.items()):
            group_bounds = {}

        for group, (lo, hi) in group_bounds.items():
            ax.text(
                (lo + hi) / 2, -0.40 - extra, group, transform=axis_coords,
                ha="center", va="top", fontsize=12, fontweight="bold", color="#526ea8",
            )
        for _, (lo, hi) in group_bounds.items():
            if hi + 1 < len(entity_types):
                ax.axvline(
                    hi + 0.5, ymin=-0.50 - extra, ymax=1.0,
                    color="#888888", linewidth=1.4, clip_on=False,
                )

        if excluded_x:
            ax.legend(
                loc="upper center", bbox_to_anchor=(0.5, -0.54 - extra),
                frameon=False, fontsize=10,
            )

        fig.subplots_adjust(bottom=0.40 + extra / 3)

        return fig

    def _predictions_per_document(self, system_name, prediction_idx=0):
        """One run's predictions, one list per document."""
        return self.predictions[system_name]["Predictions"][prediction_idx]["Content"]

    def plot_role_confusion_matrix(self, system_name, prediction_idx=0):
        """Build a role-level confusion matrix figure over the matched entities.

        "No Detail" covers entities matched by a prediction that carries no role.
        """
        confusion = self._build_role_confusion_matrix(
            self._predictions_per_document(system_name, prediction_idx),
            self.reference_annotations_list,
        )

        observed = set(confusion.keys())
        for predicted in confusion.values():
            observed.update(predicted.keys())

        roles = sorted(observed - {"No Detail"})
        labels = roles + (["No Detail"] if "No Detail" in observed else [])
        idx = {lab: i for i, lab in enumerate(labels)}
        cm = np.zeros((len(labels), len(labels)), dtype=int)

        for gold_role, predicted in confusion.items():
            for pred_role, count in predicted.items():
                cm[idx[gold_role], idx[pred_role]] += count

        fig = plt.figure(figsize=(16, 10))
        cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)
        annot_array = cm.astype(object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot_array[i, j] = str(int(cm[i, j]))

        ax = plt.gca()

        sns.heatmap(
            cm_norm,
            annot=annot_array,
            fmt="",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={"label": ""},
            vmin=0,
            vmax=1,
            linewidths=0.5,
            linecolor="white",
            ax=ax,
        )

        plt.title("Detailed type level", fontsize=16, pad=20)
        plt.ylabel("Reference", fontsize=12)
        plt.xlabel("Prediction", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        return fig
