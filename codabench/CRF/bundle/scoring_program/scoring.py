#!/usr/bin/env python
# coding: utf-8


# Imports
import json
import os
import sys
import io
import base64
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Use the scoring models shipped in the image. Must run before evaluator imports.
_SCORING_HF_CACHE = os.environ.get("SCORING_HF_CACHE", "/opt/hf_scoring_cache")
if os.path.isdir(_SCORING_HF_CACHE):
    os.environ["HF_HUB_CACHE"] = _SCORING_HF_CACHE
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

from builder import HTMLBuilder
from evaluator import ItemEvaluator, ResponseToTreatmentEvaluator
from schemas import get_items, get_language_name, get_schema, has_justification, set_language
from validate import validate_predictions

# Path
input_dir = "/app/input"  # Input from ingestion program
output_dir = "/app/output/"  # To write the scores
reference_dir = os.path.join(input_dir, "ref/")  # Ground truth data in codabench
#reference_dir = "/app/reference"  # Ground truth data in compute worker container
prediction_dir = os.path.join(input_dir, "res/")  # Prediction made by the model
score_file = os.path.join(output_dir, "scores.json")  # Scores
html_file = os.path.join(output_dir, "detailed_results.html")  # Detailed feedback


# Written by build_bundle.py next to the references of each language
LANGUAGE_FILE = "language.txt"


def read_language():
    """Language of the reference data."""
    with open(os.path.join(reference_dir, LANGUAGE_FILE), "r", encoding="utf-8") as f:
        return f.read().strip().lower()


PHASE_FILE = "phase.txt"  # beside the data: "test_phase" or "final_phase"

# Languages whose test documents are public: their log is shown in the final phase too. The same
# list as PUBLIC_LANGUAGES in the ingestion program.
PUBLIC_LANGUAGES = ("it", "en")


def logs_hidden(data_dir):
    """True in the final phase, except in PUBLIC_LANGUAGES: the log then only says whether the
    program succeeded, so that the test documents can't be read in it. Without phase.txt, the
    log is complete; without language.txt, the final-phase log is hidden."""
    phase_file = os.path.join(data_dir, PHASE_FILE)
    if not os.path.isfile(phase_file):
        return False
    with open(phase_file, "r", encoding="utf-8") as f:
        if f.read().strip() != "final_phase":
            return False
    language_file = os.path.join(data_dir, LANGUAGE_FILE)
    if os.path.isfile(language_file):
        with open(language_file, "r", encoding="utf-8") as f:
            if f.read().strip().lower() in PUBLIC_LANGUAGES:
                return False
    return True


def run_without_log(function):
    """Run function with its output, and the output of the programs it starts, sent to
    /dev/null. Then print whether it succeeded."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout, saved_stderr = os.dup(1), os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    try:
        function()
        succeeded = True
    except SystemExit as e:
        succeeded = e.code in (0, None)
    except BaseException:
        succeeded = False
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        for fd in (saved_stdout, saved_stderr, devnull):
            os.close(fd)
    print("Succeeded." if succeeded else "Failed. The log is hidden in the final phase: test your submission in the test phase.")
    sys.exit(0 if succeeded else 1)


def write_file(file, content):
    """Write content in file."""
    with open(file, "w", encoding="utf-8") as f:
        f.write(content)


def print_bar():
    """Display a bar ('----------')"""
    print("-" * 10)


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    buf.seek(0)
    fig_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    plt.close(fig)
    return fig_b64


def add_average_row(df):
    """Append an "Average" row."""
    if df.empty:
        return df
    numeric_columns = [col for col in df.columns if col != "Run"]
    average_row = {"Run": "Average"}
    for col in numeric_columns:
        numeric_values = [pd.to_numeric(value, errors="coerce") for value in df[col]]
        average_row[col] = float(np.nanmean([value for value in numeric_values if pd.notna(value)]))
    return pd.concat([df, pd.DataFrame([average_row])], ignore_index=True)


def add_average_row_with_std(df):
    """Append an "Average" row formatted as "mean ± std" per numeric column."""
    if df.empty:
        return df
    numeric_columns = [col for col in df.columns if col != "Run"]
    average_row = {"Run": "Average"}
    for col in numeric_columns:
        numeric_values = [pd.to_numeric(value, errors="coerce") for value in df[col]]
        valid_values = [value for value in numeric_values if pd.notna(value)]
        mean_val = float(np.mean(valid_values)) if valid_values else 0.0
        std_val = float(np.std(valid_values)) if valid_values else 0.0
        average_row[col] = f"{mean_val:.4f} ± {std_val:.4f}"
    return pd.concat([df, pd.DataFrame([average_row])], ignore_index=True)


def confusion_patterns_section(html_builder, title, df, caption=None):
    if df.empty:
        return ""
    content = html_builder.create_table(df)
    if caption:
        content += html_builder.create_info_box(caption, "info")
    return html_builder.create_section(title, content)


def ranking_to_bar_df(ranking, value_keys, rename_map, item_label="Class"):
    """Split a get_classification_ranking()/get_span_ranking() list into a DataFrame of
    eligible rows (for create_grouped_bar_chart_matplotlib) and a list of excluded class
    names (absent from the evaluation set), dropping the MACRO/WEIGHTED AVG rows."""
    rows = []
    excluded = []
    for name, data in ranking:
        if data.get("aggregate"):
            continue
        # Nothing to chart for a name with no score, so it gets a placeholder instead.
        if data.get("excluded") or any(key not in data for key in value_keys):
            excluded.append(name)
            continue
        row = {item_label: name}
        for key in value_keys:
            # A metric with no value becomes NaN, so matplotlib simply draws
            # no bar for it while the rest of the class is still charted.
            value = data[key]
            row[rename_map[key]] = float("nan") if value is None else value
        rows.append(row)
    return pd.DataFrame(rows), excluded


def justification_report(html_builder, evaluator, metrics):
    """French: sections on the passages supporting the class, when the system gives some"""
    html = ""

    # Span metrics grouped by each document's gold class (Run #1), the span-metrics analog
    # of the Per-Value Metrics table above.
    span_ranking = evaluator.get_span_ranking(metrics)
    html += html_builder.create_section(
        "Justification Span Ranking (by Token F1)",
        html_builder.create_info_box(
            "Evaluates the extracted justification passage against the gold one, grouped by the "
            "document's gold RECIST class."
            "<br><br>"
            "<ul>"
            "<li><strong>Token Precision / Recall / F1:</strong> computed on lowercased word "
            "multisets, pooling the true positives, false positives and false negatives across "
            "documents before dividing. A passage quoted where the reference has none is all "
            "false positives and lowers Precision; a missing passage is all false negatives and "
            "lowers Recall.</li>"
            "<li><strong>Token IoU (Jaccard):</strong> <code>TP / (TP + FP + FN)</code> on the same "
            "pooled counts, stricter than F1 and more sensitive to length mismatches.</li>"
            "<li><strong>Accuracy:</strong> share of documents whose predicted passage matches the "
            "gold one exactly. A document needing no justification counts as correct when nothing "
            "was quoted.</li>"
            "<li><strong>Exact Match:</strong> the same test over the documents that actually "
            "need a justification. Documents with an empty gold passage are left "
            "out, so this measures only whether real passages were reproduced.</li>"
            "</ul>"
            "A document that needs no justification and is given none does not contribute to the "
            "pooled token counts, so it cannot inflate Precision, Recall, F1 or IoU."
        )
        + html_builder.create_span_ranking_table(span_ranking, item_label="Class"),
    )

    span_bar_df, span_excluded = ranking_to_bar_df(
        span_ranking,
        value_keys=["token_precision", "token_recall", "token_f1", "token_iou", "span_accuracy", "exact_match"],
        rename_map={
            "token_precision": "Token Precision", "token_recall": "Token Recall",
            "token_f1": "Token F1", "token_iou": "Token IoU",
            "span_accuracy": "Accuracy", "exact_match": "Exact Match",
        },
    )
    span_bar_img, _ = html_builder.create_grouped_bar_chart_matplotlib(
        span_bar_df,
        metrics_columns=["Token Precision", "Token Recall", "Token F1", "Token IoU",
                         "Accuracy", "Exact Match"],
        group_column="Class",
        max_value=1.0,
        title="Per-Class Metrics (Justification Span)",
        ylabel="Score",
        excluded_categories=span_excluded,
        colors=["#2196F3", "#FF9800", "#8BC34A", "#9C27B0", "#00ACC1", "#EC407A"],
    )
    if span_bar_img is not None:
        html += html_builder.create_section(
            "Per-Class Metrics (Justification Span)",
            html_builder.create_chart(span_bar_img, "Justification metrics per class"),
        )

    # Class + span: the justification score kept only when the class is also right.
    class_span_ranking = evaluator.get_class_span_ranking(metrics)
    html += html_builder.create_section(
        "Class + Span Ranking (by Joint Token F1)",
        html_builder.create_info_box(
            "Reports the complete answer: the right RECIST class <strong>and</strong> the right "
            "justification, over every document."
            "<br><br>"
            "<ul>"
            "<li><strong>Joint Token F1:</strong> each document's justification Token F1, forced "
            "to 0 when the predicted class is wrong.</li>"
            "<li><strong>Joint Exact Match:</strong> the share of documents where the class is "
            "right <strong>and</strong> the justification matches exactly. The strictest figure in "
            "the report.</li>"
            "</ul>"
            "A document needing no justification scores here when the class is right and nothing "
            "was quoted, which for it is the complete answer; quoting a passage anyway loses the "
            "point."
        )
        + html_builder.create_class_span_ranking_table(class_span_ranking, item_label="Class"),
    )

    class_span_bar_df, class_span_excluded = ranking_to_bar_df(
        class_span_ranking,
        value_keys=["joint_token_f1", "joint_exact_match"],
        rename_map={"joint_token_f1": "Joint Token F1", "joint_exact_match": "Joint Exact Match"},
    )
    class_span_bar_img, _ = html_builder.create_grouped_bar_chart_matplotlib(
        class_span_bar_df,
        metrics_columns=["Joint Token F1", "Joint Exact Match"],
        group_column="Class",
        max_value=1.0,
        title="Per-Class Metrics (Class + Span)",
        ylabel="Score",
        excluded_categories=class_span_excluded,
        colors=["#2196F3", "#8BC34A"],
    )
    if class_span_bar_img is not None:
        html += html_builder.create_section(
            "Per-Class Metrics (Class + Span)",
            html_builder.create_chart(class_span_bar_img, "Joint class and justification metrics per class"),
        )

    return html


AVERAGES_CAPTION = (
    "MACRO AVG gives the same weight to each row the references contain, WEIGHTED AVG weights "
    "them by their support, and MICRO AVG is computed over every item of every document: it is "
    "the score of Main Metrics."
)


def values_report(html_builder, evaluator, metrics):
    """Sections on the values of the items, the same in every language"""
    html = ""
    empty = get_schema()["no_information"]
    n_items = len(get_items())
    with_numbers = any(spec["number"] for spec in get_schema()["items"].values())
    no_answer = f"answered <code>{empty}</code>" if empty else "gave no class"

    item_ranking = evaluator.get_item_ranking(metrics)
    content = html_builder.create_info_box(
        "Precision, Recall and F1-Score of each item of the CRF."
        "<br><br>"
        "<ul>"
        "<li><strong>Precision:</strong> of the documents where the system filled the item, "
        "how many have the right value.</li>"
        "<li><strong>Recall:</strong> of the documents where the reference fills the item, "
        "how many the system filled with the right value.</li>"
        "<li><strong>F1-Score:</strong> the harmonic mean of precision and recall.</li>"
        "<li><strong>Support:</strong> number of documents where the reference fills the "
        "item.</li>"
        "</ul>"
    ) + html_builder.create_ranking_table(item_ranking, item_label="Item", caption=AVERAGES_CAPTION)

    # A single item would be a chart of the scores above
    if n_items > 1:
        item_bar_df, item_excluded = ranking_to_bar_df(
            item_ranking,
            value_keys=["precision", "recall", "f1"],
            rename_map={"precision": "Precision", "recall": "Recall", "f1": "F1-Score"},
            item_label="Item",
        )
        item_bar_img, _ = html_builder.create_grouped_bar_chart_matplotlib(
            item_bar_df,
            metrics_columns=["Precision", "Recall", "F1-Score"],
            group_column="Item",
            max_value=1.0,
            title="Per-Item Metrics",
            ylabel="Score",
            excluded_categories=item_excluded,
            legend_y=-0.45,
        )
        if item_bar_img is not None:
            content += html_builder.create_chart(item_bar_img, "Precision, Recall and F1-Score per item")
    html += html_builder.create_section("Per-Item Metrics", content)

    pooled = (
        f" The {n_items} items have the same values, so they are counted together." if evaluator.pooled else ""
    )
    numbers = (
        " All the numbers of an item are one value, <code>number</code>, and a predicted number "
        "is right only when it is the number of the reference." if with_numbers else ""
    )
    value_ranking = evaluator.get_value_ranking(metrics)
    content = html_builder.create_info_box(
        "The same scores for each value of each item: Precision over the documents where the "
        "system gave the value, Recall over the documents where the reference has it. A value "
        f"the references don't contain is listed without score.{numbers}{pooled}"
    ) + html_builder.create_ranking_table(
        value_ranking,
        item_label="Value",
        group_label="Item",
        caption=AVERAGES_CAPTION,
    )
    # French: a single item, so its classes are charted instead of the items
    if n_items == 1:
        value_bar_df, value_excluded = ranking_to_bar_df(
            value_ranking,
            value_keys=["precision", "recall", "f1"],
            rename_map={"precision": "Precision", "recall": "Recall", "f1": "F1-Score"},
            item_label="Value",
        )
        value_bar_img, _ = html_builder.create_grouped_bar_chart_matplotlib(
            value_bar_df,
            metrics_columns=["Precision", "Recall", "F1-Score"],
            group_column="Value",
            max_value=1.0,
            title="Per-Value Metrics",
            ylabel="Score",
            excluded_categories=value_excluded,
            legend_y=-0.45,
        )
        if value_bar_img is not None:
            content += html_builder.create_chart(value_bar_img, "Precision, Recall and F1-Score per value")
    html += html_builder.create_section("Per-Value Metrics", content)

    caption = "Reference value in rows, predicted value in columns. The numbers are counts, the colours the share of each row."
    if empty:
        caption += f" The cell where both are <code>{empty}</code> is not counted in the scores."
    if with_numbers:
        caption += " A predicted number is a right number when it is the number of the reference."
    caption += pooled
    html += html_builder.create_section(
        "Confusion Matrix",
        html_builder.create_chart(fig_to_b64(evaluator.plot_confusion_matrices(metrics)), caption),
    )

    error_types = [
        f"<strong>Missed Value:</strong> the reference has a value and the system {no_answer}.",
    ]
    if empty:
        error_types.append(f"<strong>False Positive:</strong> the reference is <code>{empty}</code> and the system gave a value.")
    error_types += [
        "<strong>Wrong Value:</strong> both have a value, and they differ.",
        "<strong>Invalid Value:</strong> the system gave a value that the item doesn't have. It is not shown.",
    ]
    html += confusion_patterns_section(
        html_builder, "Top 20 Error Patterns",
        evaluator.get_error_patterns_df(metrics),
        " ".join(error_types),
    )
    return html


# Classification metrics: card, leaderboard and summary title -> key of compute_metrics(), the
# same in every language
CLASSIFICATION_COLUMNS = {
    "Micro-F1 (classification)": "micro_f1",
    "Micro-Precision (classification)": "micro_precision",
    "Micro-Recall (classification)": "micro_recall",
    "Accuracy (classification)": "accuracy",
}
JUSTIFICATION_COLUMNS = {
    "Token Precision (span detection)": "token_precision",
    "Token Recall (span detection)": "token_recall",
    "Token F1 (span detection)": "token_f1",
    "Token IoU (span detection)": "token_iou",
    "Accuracy (span detection)": "span_accuracy",
    "Exact Match (span detection)": "exact_match",
    "Joint Token F1 (class + span)": "joint_token_f1",
    "Joint Exact Match (class + span)": "joint_exact_match",
}
# French cards of the justification, as on the leaderboard
JUSTIFICATION_CARDS = [
    "Joint Token F1 (class + span)", "Token F1 (span detection)", "Token IoU (span detection)",
    "Accuracy (span detection)", "Exact Match (span detection)",
]

# Shown for the runtime of a predictions file, which is not run on the platform
NOT_MEASURED = "&mdash;"

# Scores written for the leaderboard, when the run has them
SCORE_KEYS = list(CLASSIFICATION_COLUMNS.values())
JUSTIFICATION_SCORE_KEYS = [
    "token_precision", "token_recall", "token_f1", "token_iou", "span_accuracy", "exact_match",
    "joint_token_f1", "joint_exact_match", "gold_span_support",
]

JUSTIFICATION_DEFINITIONS = """
    <br><br><strong>Justification</strong> (optional, not used for ranking)
    <br>• <strong>Token F1 (span detection):</strong> the predicted and gold justification passages are taken as multisets of lowercased words, and their true positives, false positives and false negatives are pooled across every document before dividing once: <code>F1 = 2TP / (2TP + FP + FN)</code>. A passage quoted where the reference has none is all false positives and lowers the score; a missing passage is all false negatives. A document that needs no justification and is given none contributes nothing at all, so it can neither help nor hurt.
    <br>• <strong>Token IoU (span detection):</strong> <code>TP / (TP + FP + FN)</code> on the same pooled counts. Stricter than F1 for the same overlap, because the denominator counts every token on either side once (two passages sharing 8 of 10 tokens each score F1 = 0.80 but IoU = 0.67).
    <br>• <strong>Accuracy (span detection):</strong> proportion of documents whose predicted passage matches the gold one exactly. A document that needs no justification counts as correct when nothing was quoted, so this rewards knowing when to stay silent.
    <br>• <strong>Exact Match (span detection):</strong> the same test restricted to the documents that actually <strong>need</strong> a justification, so it measures only whether real passages were reproduced.
    <br>• <strong>Joint Token F1 (class + span):</strong> each document's justification Token F1, forced to 0 when the predicted class is wrong, averaged over every document. It reports the complete answer, the right class together with the right justification.
"""
NO_JUSTIFICATION = """
    <br><br><strong>Justification</strong> (optional, not used for ranking): the system gives no <code>supporting_text</code>, so it is not evaluated.
"""


def definitions(with_justification):
    """Task and metrics, the same in every language. French adds the justification."""
    empty = get_schema()["no_information"]
    if has_justification():
        task = (
            "For each report, fill the item <code>response to treatment</code> with one of the 6 "
            "RECIST classes. Optionally, give the passage of the report supporting it "
            "(<code>supporting_text</code>)."
        )
        counted = (
            "every document. Each one has exactly one class, so Micro-F1, Micro-Precision, "
            "Micro-Recall and Accuracy are all the proportion of documents whose predicted class is "
            "the gold one."
        )
    else:
        task = (
            "For each document, fill the items of the CRF with one of their valid values, or "
            f"<code>{empty}</code> when the document says nothing about the item."
        )
        counted = (
            "every item of every document that the reference or the system fills. An item that "
            f"both leave <code>{empty}</code> is not counted. A value given where the reference is "
            f"<code>{empty}</code> is an error, and so is a value that is missed."
        )
    text = f"""
    <strong>Task:</strong> {task}
    <br><br><strong>Metric definitions</strong>
    <br>• <strong>What is counted:</strong> {counted}
    <br>• <strong>Micro-F1 (classification):</strong> <code>F1 = 2TP / (filled by the system + filled by the reference)</code>, where TP is the number of items filled with the right value, over all the items of all the documents. It <strong>is the metric used for ranking</strong>.
    <br>• <strong>Micro-Precision, Micro-Recall (classification):</strong> proportion of right values among the items filled by the system, and among the items filled by the reference.
    <br>• <strong>Accuracy (classification):</strong> proportion of right values among the items counted.
    """
    if has_justification():
        text += JUSTIFICATION_DEFINITIONS if with_justification else NO_JUSTIFICATION
    return text + """
    <br>• <strong>Inference Runtime (s):</strong> time taken to generate the submitted predictions.
    """


def main():
    """The scoring program"""
    print_bar()
    print("Scoring program")

    # The items and their values depend on the language of the phase
    language = read_language()
    set_language(language)
    print(f"Language: {get_language_name()}")

    # Validate predictions format
    validate_predictions(prediction_dir + "predictions.json", language)

    # French evaluates one item, with its justification. The other languages evaluate a whole
    # CRF, where most items have no information in the text.
    evaluator_class = ResponseToTreatmentEvaluator if has_justification() else ItemEvaluator
    evaluator = evaluator_class(prediction_dir + "predictions.json", reference_dir)

    system_name = list(evaluator.predictions.keys())[0]
    print(f"Evaluating system: {system_name}")

    # Initialize HTML builder
    html_builder = HTMLBuilder()

    # Start HTML document
    html_content = "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='UTF-8'>\n"
    html_content += "<meta name='viewport' content='width=device-width, initial-scale=1.0'>\n"
    html_content += "<title>Results - CLEF eHealth 2027 Task 2</title>\n"
    html_content += html_builder.get_css()
    html_content += "</head>\n<body>\n<div class='container'>\n"

    # Header
    html_content += html_builder.create_header(
        "Evaluation Results",
        f"CLEF eHealth 2027 - Task 2: CRF Filling ({get_language_name()})",
        f"{system_name}",
    )

    html_content += "<div class='content'>\n"

    print_bar()

    system_data = evaluator.predictions[system_name]
    num_runs = len(system_data["Predictions"])

    print(f"System: {system_name}")
    print(f"Number of runs: {num_runs}")

    # Compute metrics for all runs
    all_metrics = []
    for run_idx in range(num_runs):
        print(f"  Computing metrics for run {run_idx + 1}/{num_runs}...")
        run_metrics = evaluator.compute_metrics(system_name, run_idx)
        # None for a predictions file: not run on the platform, so not measured
        run_metrics["runtime"] = system_data["Predictions"][run_idx].get("runtime")
        all_metrics.append(run_metrics)

    # The headline metrics (leaderboard score and Main Metrics box) come from
    # run 1 only. When there are multiple runs, their full values (with
    # mean ± std) still appear in the Full Evaluation Summary table below.
    metrics = all_metrics[0]

    with_justification = "joint_token_f1" in metrics

    scores = {key: metrics[key] for key in SCORE_KEYS if key in metrics}
    if with_justification:
        scores.update({key: metrics[key] for key in JUSTIFICATION_SCORE_KEYS})
        if metrics["bert_score_f1"] is not None:
            scores["bert_score_f1"] = metrics["bert_score_f1"]
    scores.update({
        "num_docs": evaluator.num_documents,
        "num_runs": num_runs,
    })
    # Left out when not measured: the leaderboard then shows the column blank
    if metrics["runtime"] is not None:
        scores["runtime"] = metrics["runtime"]

    # Section 1: Main Metrics, ranking score first, as on the leaderboard
    metrics_dict = {title: scores[key] for title, key in CLASSIFICATION_COLUMNS.items()}
    if has_justification():
        # Always shown, blank when the system gives no justification, so the block keeps the
        # same shape for every system.
        metrics_dict.update({
            title: scores.get(JUSTIFICATION_COLUMNS[title], "&mdash;") for title in JUSTIFICATION_CARDS
        })
    metrics_dict["Inference Runtime (s)"] = scores.get("runtime", NOT_MEASURED)

    html_content += html_builder.create_section(
        "Main Metrics" + (" (Run 1)" if num_runs > 1 else ""),
        html_builder.create_metrics_grid(metrics_dict),
    )

    # Add info about the task and what each metric means
    html_content += html_builder.create_info_box(definitions(with_justification), "info")

    if num_runs > 1:
        info_msg = f"""
        <strong>Multiple Runs Detected:</strong> This system was evaluated with {num_runs} different runs
        (e.g., different seeds). The metrics above, as well as the visualizations and detailed tables below,
        are all based on <strong>run #1</strong>. The mean ± standard deviation across all runs is available
        in the Full Evaluation Summary table at the bottom of this page.
        """
        html_content += html_builder.create_info_box(info_msg, "info")

    # Detailed sections, on run 1
    html_content += values_report(html_builder, evaluator, metrics)
    if with_justification:
        html_content += justification_report(html_builder, evaluator, metrics)

    # Summary: one row per run, plus an Average row
    columns = dict(CLASSIFICATION_COLUMNS)
    has_bert_score = any(m.get("bert_score_f1") is not None for m in all_metrics)
    if with_justification:
        columns.update(JUSTIFICATION_COLUMNS)
        if has_bert_score:
            columns["BERTScore F1 (span detection)"] = "bert_score_f1"
    columns["Inference Runtime (s)"] = "runtime"
    summary_df = pd.DataFrame([
        {"Run": run_idx, **{
            title: NOT_MEASURED if key == "runtime" and m.get(key) is None else m.get(key)
            for title, key in columns.items()
        }}
        for run_idx, m in enumerate(all_metrics, 1)
    ])
    if num_runs > 1:
        summary_df = add_average_row_with_std(summary_df)

    summary_notes = []
    if with_justification:
        summary_notes.append(
            "<strong>Joint Exact Match (class + span):</strong> share of documents where the class "
            "is right <strong>and</strong> the justification matches exactly. The strictest figure "
            "in the report."
        )
    if has_bert_score:
        summary_notes.append(
            "<strong>BERTScore F1:</strong> semantic similarity using contextual embeddings "
            "(multilingual model, <code>lang='fr'</code>, baseline-rescaled). It can catch a correct "
            "reformulation that the lexical metrics above would otherwise penalize."
        )
    if num_runs > 1:
        summary_notes.append(
            "<strong>Average row:</strong> mean plus or minus standard deviation across all "
            "submitted runs."
        )
    summary = html_builder.create_table(summary_df, "")
    if summary_notes:
        summary += html_builder.create_info_box("<br>".join(f"• {note}" for note in summary_notes), "info")
    html_content += html_builder.create_section("Full Evaluation Summary", summary)

    # Footer
    html_content += "</div>\n"  # Close content
    html_content += """
    <div class="footer">
    </div>
    """
    html_content += "</div>\n</body>\n</html>"

    # Write complete HTML file
    write_file(html_file, html_content)

    # Write scores
    print_bar()
    print("Scoring program finished. Writing scores.")
    print(scores)
    write_file(score_file, json.dumps(scores))

    print(f"\nHTML report generated: {html_file}")
    print_bar()


if __name__ == "__main__":
    print("Running...")
    if logs_hidden(reference_dir):
        run_without_log(main)
    else:
        main()
    print("Finished")
