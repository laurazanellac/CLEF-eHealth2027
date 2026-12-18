"""Run the full Codabench loop locally, for one language: ingestion -> prediction -> scoring.

Build the data first (build_bundle.py). The results go to local_run/<language>/.

Usage:
    python run_local_pipeline.py --language fr [--phase final_phase] [--model path/to/model.py]
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLE_DIR = ROOT / "bundle"
INGESTION_PROGRAM_DIR = BUNDLE_DIR / "ingestion_program"
SCORING_PROGRAM_DIR = BUNDLE_DIR / "scoring_program"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--language", choices=["fr", "it", "en", "de"], required=True)
parser.add_argument("--phase", choices=["test_phase", "final_phase"], default="test_phase")
parser.add_argument("--model", type=Path, help="default: starting_kit_<LANGUAGE> of the bundle")
args = parser.parse_args()
if args.model is None:
    args.model = BUNDLE_DIR / f"starting_kit_{args.language.upper()}" / "model.py"
if not args.model.is_file():
    parser.error(f"{args.model} not found, give your system with --model")

INPUT_DATA_DIR = BUNDLE_DIR / args.phase / args.language / "input_data"
REFERENCE_DATA_DIR = BUNDLE_DIR / args.phase / args.language / "reference_data"

WORK_DIR = ROOT / "local_run" / args.phase / args.language
SUBMISSION_DIR = WORK_DIR / "ingested_program"
MODEL_CACHE_DIR = ROOT / "local_run" / "model_cache"
INGESTION_OUTPUT_DIR = WORK_DIR / "ingestion_output"
SCORING_INPUT_DIR = WORK_DIR / "scoring_input"
SCORING_OUTPUT_DIR = WORK_DIR / "scoring_output"


def print_bar():
    print("=" * 80)


def run_ingestion():
    print_bar()
    print("Running the ingestion program")
    print_bar()

    if SUBMISSION_DIR.exists():
        shutil.rmtree(SUBMISSION_DIR)
    SUBMISSION_DIR.mkdir(parents=True)
    shutil.copy(args.model, SUBMISSION_DIR / "model.py")

    if INGESTION_OUTPUT_DIR.exists():
        shutil.rmtree(INGESTION_OUTPUT_DIR)
    INGESTION_OUTPUT_DIR.mkdir(parents=True)

    sys.path.insert(0, str(INGESTION_PROGRAM_DIR))
    sys.path.insert(0, str(SUBMISSION_DIR))
    import ingestion

    # ingestion.py hardcodes /app/... paths at module level
    ingestion.input_dir = str(INPUT_DATA_DIR)
    ingestion.output_dir = str(INGESTION_OUTPUT_DIR)
    ingestion.submission_dir = str(SUBMISSION_DIR)
    ingestion.model_cache_dir = str(MODEL_CACHE_DIR)

    ingestion.main()
    return INGESTION_OUTPUT_DIR / "predictions.json"


def run_scoring(predictions_file):
    print_bar()
    print("Running the scoring program")
    print_bar()

    # Lay out scoring_input/res/predictions.json and scoring_input/ref/
    # to mirror what Codabench passes to the scoring program
    res_dir = SCORING_INPUT_DIR / "res"
    ref_dir = SCORING_INPUT_DIR / "ref"
    if SCORING_INPUT_DIR.exists():
        shutil.rmtree(SCORING_INPUT_DIR)
    res_dir.mkdir(parents=True)
    ref_dir.mkdir(parents=True)

    shutil.copy(predictions_file, res_dir / "predictions.json")
    for ref_file in REFERENCE_DATA_DIR.iterdir():
        shutil.copy(ref_file, ref_dir / ref_file.name)

    if SCORING_OUTPUT_DIR.exists():
        shutil.rmtree(SCORING_OUTPUT_DIR)
    SCORING_OUTPUT_DIR.mkdir(parents=True)

    sys.path.insert(0, str(SCORING_PROGRAM_DIR))
    import scoring  # noqa: E402

    # scoring.py hardcodes /app/... paths at module level
    scoring.input_dir = str(SCORING_INPUT_DIR)
    scoring.output_dir = str(SCORING_OUTPUT_DIR)
    scoring.reference_dir = str(ref_dir)
    scoring.prediction_dir = str(res_dir) + os.sep
    scoring.score_file = str(SCORING_OUTPUT_DIR / "scores.json")
    scoring.html_file = str(SCORING_OUTPUT_DIR / "detailed_results.html")

    scoring.main()


def main():
    predictions_file = run_ingestion()
    run_scoring(predictions_file)

    print_bar()
    print("Pipeline completed successfully")
    print_bar()
    print(f"Predictions: {predictions_file}")
    print(f"Scores:      {SCORING_OUTPUT_DIR / 'scores.json'}")
    print(f"HTML report: {SCORING_OUTPUT_DIR / 'detailed_results.html'}")


if __name__ == "__main__":
    main()
