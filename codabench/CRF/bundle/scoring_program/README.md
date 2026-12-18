# Scoring program

Compares `predictions.json` with the references of the phase, and writes `scores.json` (leaderboard) and `detailed_results.html` (report).

- `scoring.py`: main program, scores and report
- `schemas.py`: items and valid values of each language, comparison of values
- `validate.py`: checks the format of the predictions, warns about unknown items and values
- `evaluator.py`: metrics
- `builder.py`: HTML and charts of the report

## Steps

1. **Read the language** in `language.txt`, beside the references, and select its schema.
2. **Validate** `predictions.json`. Scoring stops if it is for another language.
3. **Align** the predictions and the references by document name. A missing or extra document is an error.
4. **Compute** the metrics of each run.
5. **Write** the scores of run 1, and the report.

The metrics are described on the "Evaluation" page of the competition (`pages/evaluation.md`).

## Scores

| Keys | When |
|---|---|
| `micro_f1` (ranking), `micro_precision`, `micro_recall`, `accuracy` | always |
| `joint_token_f1`, `joint_exact_match`, `token_precision`, `token_recall`, `token_f1`, `token_iou`, `span_accuracy`, `exact_match`, `gold_span_support` | French, when the system gives a `supporting_text` |
| `runtime`, `num_docs`, `num_runs` | always |

The French leaderboard scores are computed as in PARTAGES CU5b, so they can be compared with it. The macro averages of the report differ: a class absent from the references is left out, where PARTAGES counted it as 0. Its BERTScore is turned off (`USE_BERTSCORE` in `evaluator.py`).

## Data that stays on a compute worker

`reference_dir` is `/app/input/ref/` when Codabench provides the references, and `/app/reference` when they are mounted on the compute worker. `build_bundle.py` builds the second version (`dist/scoring_program_local_data.zip`). In both cases `language.txt` must be beside the references.
