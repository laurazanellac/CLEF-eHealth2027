#!/usr/bin/env python
# coding: utf-8


# Imports
import json
import os
import sys
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
import pandas as pd

from builder import HTMLBuilder
from evaluator import NEREvaluator
from schemas import (
    get_language_name,
    get_role_entity_mapping,
    get_valid_role_values,
    set_language,
)
from validate import validate_predictions

# Path
input_dir = "/app/input"  # Input from ingestion program
output_dir = "/app/output/"  # To write the scores
reference_dir = os.path.join(input_dir, "ref/")  # Ground truth data
#reference_dir = "/app/reference"  # Ground truth data mounted on the compute worker (data that cannot leave its site)
prediction_dir = os.path.join(input_dir, "res/")  # Prediction made by the model
score_file = os.path.join(output_dir, "scores.json")  # Scores
html_file = os.path.join(output_dir, "detailed_results.html")  # Detailed feedback

# Placed by the organizers beside the reference documents: says which language the phase is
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


def section_divider(title):
    """A visually distinct heading that separates the report into its major evaluation
    blocks, one level above the regular create_section() boxes within each block."""
    return f"""
    <hr style="margin: 48px 0 16px 0; border: none; border-top: 3px solid #667eea;">
    <h1 style="color: #667eea; font-size: 1.6em; margin-bottom: 4px;">{title}</h1>
    """

def add_average_row_with_std(df):
    """Append an "Average" row formatted as "mean ± std" per numeric column."""
    if df.empty:
        return df
    numeric_columns = [col for col in df.columns if col != "Run"]
    average_row = {"Run": "Average"}
    for col in numeric_columns:
        numeric_values = [pd.to_numeric(value, errors="coerce") for value in df[col]]
        valid_values = [value for value in numeric_values if pd.notna(value)]
        if not valid_values:
            # A column with nothing numeric in it, such as the role columns for a system
            # that predicts no role. Averaging to zero would read as a real score.
            average_row[col] = ""
            continue
        mean_val = float(np.mean(valid_values))
        std_val = float(np.std(valid_values))
        average_row[col] = f"{mean_val:.4f} ± {std_val:.4f}"
    return pd.concat([df, pd.DataFrame([average_row])], ignore_index=True)


def role_aggregates(breakdown, overall):
    """MACRO, WEIGHTED and MICRO over a role breakdown, by group or by role type.

    `breakdown` maps a name to its two accuracies, matched count and support;
    `overall` carries the pooled figures that MICRO reports.
    """
    items = list(breakdown.values())
    if not items:
        return {}

    total_support = sum(v["support"] for v in items)
    total_matched = sum(v["matched"] for v in items)

    return {
        "MACRO": {
            "accuracy_role_entities": float(np.mean([v["accuracy_role_entities"] for v in items])),
            "accuracy_role_total": float(np.mean([v["accuracy_role_total"] for v in items])),
        },
        "WEIGHTED": {
            "accuracy_role_entities": (
                sum(v["accuracy_role_entities"] * v["matched"] for v in items) / total_matched
                if total_matched else 0.0
            ),
            "accuracy_role_total": (
                sum(v["accuracy_role_total"] * v["support"] for v in items) / total_support
                if total_support else 0.0
            ),
        },
        "MICRO": {
            "accuracy_role_entities": overall["accuracy_role_entities"],
            "accuracy_role_total": overall["accuracy_role_total"],
        },
    }


def build_role_ranking(data, aggregates=None, inventory=None):
    """Rows for a detailed type ranking table, best first.

    `data` maps a name (a role group or a role) to its two accuracies and support.
    `inventory` is the full set of names the table lists, so a role group or role
    value that the schema defines but this split never uses still gets a row,
    without numbers.
    """
    rows = []
    for name in sorted(set(data) | set(inventory or ())):
        metrics = data.get(name)
        if metrics is None:
            rows.append((name, {"excluded": True}))
        else:
            # No score over the detected entities when the system detected none of them.
            detected_shown = metrics["matched"] > 0
            rows.append((name, {
                "accuracy_role_entities": metrics["accuracy_role_entities"] if detected_shown else None,
                "accuracy_role_total": metrics["accuracy_role_total"],
                "support": metrics["support"],
                "matched": metrics["matched"] if detected_shown else None,
            }))

    rows.sort(
        key=lambda x: -1 if x[1].get("excluded") else (x[1]["accuracy_role_total"] or 0.0),
        reverse=True,
    )

    if aggregates:
        for agg_type in ["MACRO", "WEIGHTED", "MICRO"]:
            rows.append((f"{agg_type} AVG", {**aggregates[agg_type], "aggregate": True}))

    return rows


# Scores: card, leaderboard and summary title -> key, the same in every language
MAIN_COLUMNS = {
    "Entity micro-F1": "f1_entity",
    "Entity micro-Precision": "precision_entity",
    "Entity micro-Recall": "recall_entity",
    "Token micro-F1": "f1_token",
    "Token Accuracy": "accuracy_token",
    "Document Accuracy": "accuracy_document",
}
SUMMARY_COLUMNS = {
    "Entity micro-F1": "f1",
    "Entity micro-Precision": "precision",
    "Entity micro-Recall": "recall",
    "Token micro-F1": "token_f1",
    "Token micro-Precision": "token_precision",
    "Token micro-Recall": "token_recall",
    "Token Accuracy": "accuracy",
    "Document Accuracy": "doc_accuracy",
}
DETAIL_DETECTED = "Detailed Type Accuracy (detected)"
DETAIL_TOTAL = "Detailed Type Accuracy (all gold)"
# Shown for the runtime of a predictions file, which is not run on the platform
NOT_MEASURED = "&mdash;"


def averages_caption(name, unit):
    """What the three average rows of a table are"""
    return (
        f"MACRO AVG gives the same weight to each {name} the references contain, WEIGHTED AVG "
        f"weights them by their support, and MICRO AVG pools every {unit} of every document: it "
        f"is the {unit} score of Main Metrics."
    )


def error_patterns_section(html_builder, title, df, error_types):
    """The most frequent errors, or a note when there is none"""
    if df is None or df.empty:
        return html_builder.create_section(title, html_builder.create_info_box("No error.", "info"))
    return html_builder.create_section(
        title, html_builder.create_info_box(error_types, "info") + html_builder.create_table(df, "")
    )


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    buf.seek(0)
    fig_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    plt.close(fig)
    return fig_b64


def main():
    """The scoring program"""
    print_bar()
    print("Scoring program")

    OVERLAP_THRESHOLD = 0.8 # threshold for overlap matching (Dice coefficient)

    # The label schema depends on the language of the phase
    language = read_language()
    set_language(language)
    print(f"Language: {get_language_name()}")

    # Validate predictions format
    validate_predictions(prediction_dir + "predictions.json", language)

    # Create evaluator
    evaluator = NEREvaluator(
        prediction_dir + "predictions.json",
        reference_dir,
        threshold=OVERLAP_THRESHOLD,
    )

    system_name = list(evaluator.predictions.keys())[0]
    print(f"Evaluating system: {system_name}")
    print(f"Overlap threshold: {OVERLAP_THRESHOLD}")

    # Initialize HTML builder
    html_builder = HTMLBuilder()

    # Start HTML document
    html_content = "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='UTF-8'>\n"
    html_content += "<meta name='viewport' content='width=device-width, initial-scale=1.0'>\n"
    html_content += "<title>Results - CLEF eHealth 2027 Task 1</title>\n"
    html_content += html_builder.get_css()
    html_content += "</head>\n<body>\n<div class='container'>\n"

    # Header
    html_content += html_builder.create_header(
        "Evaluation Results",
        f"CLEF eHealth 2027 - Task 1: De-identification ({get_language_name()})",
        f"{system_name}",
    )

    html_content += "<div class='content'>\n"

    print_bar()

    # Get system name and check number of runs
    system_name = list(evaluator.predictions.keys())[0]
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
    all_metrics_run1 = all_metrics[0]

    metrics_entities = all_metrics_run1["entities"]
    metrics_roles = all_metrics_run1["roles"]

    scores = {
        "f1_entity": metrics_entities["f1"],
        "recall_entity": metrics_entities["recall"],
        "precision_entity": metrics_entities["precision"],
        "f1_token": metrics_entities["token_f1"],
        "precision_token": metrics_entities["token_precision"],
        "recall_token": metrics_entities["token_recall"],
        "accuracy_token": metrics_entities["accuracy"],
        "accuracy_document": metrics_entities["doc_accuracy"],
        "num_docs": evaluator.num_documents,
        "num_runs": num_runs,
    }
    # Left out when not measured: the leaderboard then shows the column blank
    if all_metrics_run1["runtime"] is not None:
        scores["runtime"] = all_metrics_run1["runtime"]

    # Add role scores if available
    if metrics_roles["has_predictions"]:
        scores["accuracy_detailed_type_detected"] = metrics_roles["accuracy_role_entities"]
        scores["accuracy_detailed_type_all"] = metrics_roles["accuracy_role_total"]

    # Compute role metrics aggregations (MACRO, WEIGHTED, MICRO)
    role_type_metrics_agg = {}
    role_group_metrics_agg = {}
    if metrics_roles["has_predictions"]:
        role_type_metrics_agg = role_aggregates(
            metrics_roles.get("by_role_type", {}), metrics_roles
        )
        role_group_metrics_agg = role_aggregates(
            metrics_roles.get("by_role_group", {}), metrics_roles
        )

    # Section 1: Main Metrics, named as on the leaderboard
    has_details = bool(get_role_entity_mapping())
    metrics_dict = {title: scores[key] for title, key in MAIN_COLUMNS.items()}
    if has_details:
        # Always shown, blank when the system predicted no detailed type or when no entity
        # with one was matched, so the block keeps the same shape for every system.
        metrics_dict[DETAIL_DETECTED] = (
            scores["accuracy_detailed_type_detected"]
            if metrics_roles["has_predictions"] and metrics_roles["matched"] > 0
            else ""
        )
    metrics_dict["Inference Runtime (s)"] = scores.get("runtime", NOT_MEASURED)

    html_content += html_builder.create_section(
        "Main Metrics" + (" (Run 1)" if num_runs > 1 else ""),
        html_builder.create_metrics_grid(metrics_dict),
    )

    # Task and metric definitions
    detail_msg = f"""
    <br><br><strong>Detailed type</strong> (optional, not used for ranking): if the system also predicts the
    <code>pii_type_detail</code> of its entities, it is evaluated in the last part of the report. A detailed type
    is right when the entity matches <strong>and</strong> the predicted detailed type is the gold one. Gold entities
    whose category has no detailed type are left out.
    <br>• <strong>{DETAIL_DETECTED}:</strong> proportion of right detailed types among the gold entities the
    system matched. The charts and tables on detailed types are based on this figure.
    <br>• <strong>{DETAIL_TOTAL}:</strong> proportion of right detailed types among all the gold entities that
    have one, so the ones the system never matched count as wrong.
    """ if has_details else ""
    info_msg = f"""
    <strong>Task:</strong> For each document, find the spans of personally identifiable information (PII), each
    with its category (<code>pii_type_category</code>). A prediction matches a gold entity when their spans overlap
    with a Dice coefficient &ge; {OVERLAP_THRESHOLD} <strong>and</strong> the category is the same.
    <br><br><strong>Metric definitions</strong>
    <br>• <strong>Entity micro-F1:</strong> <code>F1 = 2TP / (predicted entities + gold entities)</code>, where TP
    is the number of matched entities, pooled over all the categories and documents. It <strong>is the metric used
    for ranking</strong>.
    <br>• <strong>Entity micro-Precision, Entity micro-Recall:</strong> proportion of matched entities among the predicted
    entities, and among the gold entities.
    <br>• <strong>Token micro-F1:</strong> the same F1 on the BIO tags of each word, B- and I- tags only.
    <br>• <strong>Token Accuracy:</strong> proportion of words with the right BIO tag, O included.
    <br>• <strong>Document Accuracy:</strong> proportion of documents where every gold entity is matched and
    nothing else is predicted. A document without PII is right when the system predicts nothing in it.
    {detail_msg}
    <br>• <strong>Inference Runtime (s):</strong> time taken to generate the submitted predictions.
    """
    html_content += html_builder.create_info_box(info_msg, "info")

    if num_runs > 1:
        info_msg = f"""
        <strong>Multiple Runs Detected:</strong> This system was evaluated with {num_runs} different runs
        (e.g., different seeds). The metrics above, as well as the visualizations and detailed tables below,
        are all based on <strong>run #1</strong>. The mean ± standard deviation across all runs is available
        in the Full Evaluation Summary table at the bottom of this page.
        """
        html_content += html_builder.create_info_box(info_msg, "info")

    # Per-class scores: entity level, then token level
    scores_explained = (
        "<br><br><ul>"
        "<li><strong>Precision:</strong> of the {unit} the system predicted with this {name}, how many are right.</li>"
        "<li><strong>Recall:</strong> of the gold {unit} with this {name}, how many the system found.</li>"
        "<li><strong>F1-Score:</strong> the harmonic mean of precision and recall.</li>"
        "<li><strong>Support:</strong> number of gold {unit} with this {name}.</li>"
        "</ul>"
        "A {name} the evaluation set doesn't contain is listed without score."
    )
    html_content += html_builder.create_section(
        "Per-Category Metrics (entity level)",
        html_builder.create_info_box(
            "Precision, Recall and F1-Score of each PII category, on whole entities."
            + scores_explained.format(unit="entities", name="category")
        )
        + html_builder.create_ranking_table(
            evaluator.get_entity_ranking(metrics_entities), item_label="Category",
            caption=averages_caption("category", "entity"),
        )
        + html_builder.create_chart(
            fig_to_b64(evaluator.plot_metrics_per_class(system_name, metrics_entities)),
            "Precision, Recall and F1-Score per category",
        ),
    )
    html_content += html_builder.create_section(
        "Per-Label Metrics (token level)",
        html_builder.create_info_box(
            "Precision, Recall and F1-Score of each BIO tag, word by word."
            + scores_explained.format(unit="words", name="tag")
        )
        + html_builder.create_ranking_table(
            evaluator.get_token_ranking(metrics_entities), item_label="Token Label",
            caption=averages_caption("tag", "word"),
        )
        + html_builder.create_chart(
            fig_to_b64(evaluator.plot_token_metrics_per_class(system_name, metrics_entities)),
            "Precision, Recall and F1-Score per tag",
        ),
    )

    # Confusion matrices: entity level, then token level
    matrix_caption = (
        "Reference {unit} in rows, predicted {unit} in columns. The numbers are counts, the colours "
        "the share of each row. <code>O</code> is no PII: a gold {thing} the system missed is in the "
        "<code>O</code> column, a predicted {thing} that isn't in the reference in the <code>O</code> row."
    )
    html_content += html_builder.create_section(
        "Confusion Matrix (entity level)",
        html_builder.create_chart(
            fig_to_b64(evaluator.build_entity_confusion_matrix(system_name, prediction_idx=0)),
            matrix_caption.format(unit="category", thing="entity"),
        ),
    )
    html_content += html_builder.create_section(
        "Confusion Matrix (token level)",
        html_builder.create_chart(
            fig_to_b64(evaluator.plot_confusion_matrix(system_name, metrics_entities)),
            matrix_caption.format(unit="tag", thing="word"),
        ),
    )

    # Most frequent errors: entity level, then token level
    html_content += error_patterns_section(
        html_builder, "Top 20 Error Patterns (entity level)",
        evaluator.get_entity_confusion_patterns_df(system_name, prediction_idx=0, top_n=20),
        "<strong>Missed Entity:</strong> a gold entity no prediction matches. "
        "<strong>False Positive:</strong> a predicted entity that matches no gold one. "
        "<strong>Wrong Category:</strong> the spans match but the categories differ.",
    )
    html_content += error_patterns_section(
        html_builder, "Top 20 Error Patterns (token level)",
        evaluator.get_confusion_patterns_df(system_name, prediction_idx=0, top_n=20),
        "<strong>Missed Token:</strong> a word of a gold entity tagged <code>O</code>. "
        "<strong>False Positive:</strong> a word outside the gold entities tagged as PII. "
        "<strong>Wrong Label:</strong> both are PII, with different tags.",
    )

    # Detailed types, in the languages that have them
    if has_details:
        html_content += section_divider("Detailed Type Evaluation")

    if has_details and metrics_roles["has_predictions"]:
        role_group_ranking = build_role_ranking(
            metrics_roles.get("by_role_group", {}), role_group_metrics_agg,
            inventory=get_role_entity_mapping().keys(),
        )
        html_content += html_builder.create_section(
            "Per-Group Metrics (detailed type)",
            html_builder.create_role_ranking_table(role_group_ranking, item_label="Group"),
        )

        role_ranking = build_role_ranking(
            metrics_roles.get("by_role_type", {}), role_type_metrics_agg,
            inventory=set().union(*get_valid_role_values().values()),
        )
        html_content += html_builder.create_section(
            "Per-Value Metrics (detailed type)",
            html_builder.create_role_ranking_table(role_ranking, item_label="Detailed Type")
            + html_builder.create_chart(
                fig_to_b64(evaluator.plot_role_metrics_per_class(system_name, prediction_idx=0)),
                "Detailed type accuracy per category, over the detected entities",
            ),
        )

        html_content += html_builder.create_section(
            "Confusion Matrix (detailed type)",
            html_builder.create_chart(
                fig_to_b64(evaluator.plot_role_confusion_matrix(system_name, prediction_idx=0)),
                "Reference detailed type in rows, predicted detailed type in columns, over the gold "
                "entities the system matched. The numbers are counts, the colours the share of each "
                "row. <code>No Detail</code>: the matching prediction gives no detailed type.",
            ),
        )

        html_content += error_patterns_section(
            html_builder, "Top 20 Error Patterns (detailed type)",
            metrics_roles.get("confusion_patterns_df", pd.DataFrame()),
            "<strong>Wrong Detailed Type:</strong> the entity matches, but its detailed type is not "
            "the gold one.",
        )
    elif has_details:
        html_content += html_builder.create_info_box(
            "<strong>No detailed type predicted:</strong> this submission gives no "
            "<code>pii_type_detail</code> to evaluate, so no section is reported. "
            "Predicting it is optional and never affects the ranking.",
            "info",
        )

    # Full Evaluation Summary: one row per run
    columns = dict(SUMMARY_COLUMNS)
    summary_rows = []
    for run_idx, m in enumerate(all_metrics, 1):
        row = {"Run": run_idx, **{title: m["entities"][key] for title, key in columns.items()}}
        if has_details:
            # Total is blank only when no detailed type was predicted at all; Detected is also
            # blank when no entity with one was matched, a division by zero, not a zero.
            run_roles = m["roles"]
            row[DETAIL_DETECTED] = (
                run_roles["accuracy_role_entities"]
                if run_roles["has_predictions"] and run_roles["matched"] > 0
                else ""
            )
            row[DETAIL_TOTAL] = run_roles["accuracy_role_total"] if run_roles["has_predictions"] else ""
        row["Inference Runtime (s)"] = NOT_MEASURED if m["runtime"] is None else m["runtime"]
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    if num_runs > 1:
        summary_df = add_average_row_with_std(summary_df)

    summary = html_builder.create_table(summary_df, "")
    if num_runs > 1:
        summary += html_builder.create_info_box(
            "• <strong>Average row:</strong> mean plus or minus standard deviation across all "
            "submitted runs.",
            "info",
        )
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
