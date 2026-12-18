#!/usr/bin/env python3
"""Fill the bundle with the official CLEF eHealth 2027 data and zip it for Codabench.

For each phase and each language:
    bundle/<phase>/<language>/input_data/      <id>.txt  + language.txt
    bundle/<phase>/<language>/reference_data/  <id>.json + language.txt

The phases are test_phase (the development sets) and final_phase (the test sets).
The reference files have the format of the datasets: {"text", "id", "spans"}.

language.txt holds the language code. It is how the ingestion and scoring programs know
which language a phase is.

The zips go to dist/:
    bundle_DEID.zip                     to upload to Codabench
    ingestion_program_local_data.zip    the same programs, reading the data from /app/data and
    scoring_program_local_data.zip      /app/reference, for data that stays on a compute worker

Requires: pip install pyarrow huggingface_hub, and an access to the datasets of the
CLEF-eHealth organization on Hugging Face (hf auth login) for those that are not in data/.

Usage:
    python build_bundle.py [--phases test_phase final_phase] [--languages fr it en de]
    python build_bundle.py --zip-only
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "bundle"
DIST = ROOT / "dist"
DATA = ROOT.parents[1] / "data"  # local copies of the datasets, used first

DATASETS = {
    "fr": "PARHAF-de_identification-FR",
    "it": "eCREAM-de_identification-IT",
    "en": "eCREAM-de_identification-EN",
    "de": "GraSCCo-de_identification-DE",
}
# Split of each phase
PHASES = {
    "test_phase": "dev",
    "final_phase": "dev",  # TO DO: "test" once the test sets are ready
}
NOT_IN_BUNDLE = ("__pycache__", "local_run", ".DS_Store", "venv_deid")  # venv_deid: environment of the local tests (README)


def parquet_file(dataset, split):
    """Parquet file of a split: from data/ when the dataset is there, else from Hugging Face."""
    local = sorted((DATA / dataset / "data").glob(f"{split}[-.]*parquet"))
    if local:
        return local[0]

    from huggingface_hub import HfApi, hf_hub_download

    repo = f"CLEF-eHealth/{dataset}"
    names = [
        name
        for name in HfApi().list_repo_files(repo, repo_type="dataset")
        if name.startswith((f"data/{split}-", f"data/{split}.")) and name.endswith(".parquet")
    ]
    if len(names) != 1:
        raise SystemExit(f"{repo}: expected one parquet file for '{split}', found {names}")
    return Path(hf_hub_download(repo, names[0], repo_type="dataset"))


def write_text(path, text):
    # newline="" writes the text as it is, so the offsets stay valid
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def build_language(phase, language):
    split = PHASES[phase]
    import pyarrow.parquet as pq

    source = parquet_file(DATASETS[language], split)
    documents = pq.read_table(source).to_pylist()

    folder = BUNDLE / phase / language
    if folder.exists():
        shutil.rmtree(folder)
    inputs, references = folder / "input_data", folder / "reference_data"
    inputs.mkdir(parents=True)
    references.mkdir()

    names = set()
    spans = 0
    for document in documents:
        name = str(document["id"])
        if name in names or name == "language" or "/" in name:
            raise SystemExit(f"{DATASETS[language]}: invalid or duplicate id '{name}'")
        names.add(name)
        for span in document["spans"]:
            if document["text"][span["begin"]:span["end"]] != span["text"]:
                raise SystemExit(f"{DATASETS[language]}: wrong offsets in '{name}': {span}")
        spans += len(document["spans"])

        write_text(inputs / f"{name}.txt", document["text"])
        reference = {"text": document["text"], "id": name, "spans": document["spans"]}
        write_text(references / f"{name}.json", json.dumps(reference, ensure_ascii=False, indent=2))

    for directory in (inputs, references):
        write_text(directory / "language.txt", language)
        write_text(directory / "phase.txt", phase)
    print(f"{phase}/{language}: {len(names)} documents, {spans} spans ({source})")


def zip_folder(folder, target, replace=()):
    """Zip the content of a folder. `replace` lists (file name, old text, new text)."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_dir() or any(part in NOT_IN_BUNDLE for part in path.relative_to(folder).parts):
                continue
            content = path.read_bytes()
            for name, old, new in replace:
                if path.name == name:
                    if content.count(old.encode()) != 1:
                        raise SystemExit(f"{path}: expected '{old}' once")
                    content = content.replace(old.encode(), new.encode())
            archive.writestr(str(path.relative_to(folder)), content)
    print(f"{target.relative_to(ROOT)}: {target.stat().st_size / 1e6:.1f} MB")


def build_zips():
    DIST.mkdir(exist_ok=True)
    zip_folder(BUNDLE, DIST / "bundle_DEID.zip")
    zip_folder(
        BUNDLE / "ingestion_program",
        DIST / "ingestion_program_local_data.zip",
        [("ingestion.py", 'input_dir = "/app/input_data/"', 'input_dir = "/app/data/"')],
    )
    zip_folder(
        BUNDLE / "scoring_program",
        DIST / "scoring_program_local_data.zip",
        [("scoring.py", 'reference_dir = os.path.join(input_dir, "ref/")', 'reference_dir = "/app/reference"')],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    parser.add_argument("--languages", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--zip-only", action="store_true", help="keep the data already in the bundle")
    args = parser.parse_args()

    if not args.zip_only:
        for phase in args.phases:
            for language in args.languages:
                build_language(phase, language)
    build_zips()


if __name__ == "__main__":
    main()
