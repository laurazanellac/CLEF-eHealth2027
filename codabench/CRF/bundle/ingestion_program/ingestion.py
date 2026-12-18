#!/usr/bin/env python
# coding: utf-8

# The ingestion program is the program that:
# 1. Take participant's code submission
# 2. Give the language of the phase to the participant's code (CLEF_LANGUAGE)
# 3. Check if no additional files are present or generated during ingestion
# 4. Forward predictions to the scoring program

# Imports
import json
import os
import shutil
import subprocess
import sys
import select
import time
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit

import document_parser

# Paths
input_dir = "/app/input_data/"  # Data
#input_dir = "/app/data/"  # Data mounted on the compute worker (data that cannot leave its site)
output_dir = "/app/output/"  # For the predictions
program_dir = "/app/program"
submission_dir = "/app/ingested_program"  # The code submitted
model_cache_dir = "/app/model_cache"  # Where git-cloned model repos are cached
sys.path.append(output_dir)
sys.path.append(program_dir)
sys.path.append(submission_dir)


def print_bar():
    """Display a bar ('----------')"""
    print("-" * 60)


def is_git_url(model_name_or_path):
    """Return True if value looks like a git repo URL rather than a HF hub id or local path."""
    return model_name_or_path.startswith(("http://", "https://", "git@")) or model_name_or_path.endswith(".git")


def redact_url(url):
    """Hide the password or token of a URL so it never reaches logs or predictions"""
    parts = urlsplit(url)
    if parts.password is None:
        return url
    netloc = f"{parts.username}:***@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit(parts._replace(netloc=netloc))


def _checked_out_locally(target_dir, revision):
    """Try to checkout 'revision' using only local refs"""
    result = subprocess.run(
        ["git", "checkout", revision],
        cwd=target_dir,
        capture_output=True,
    )
    return result.returncode == 0

###########################
def _dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def _run_unless_stalled(cmd, cwd=None, watch_dir=None, stall_timeout=240):
    """Run cmd, killing it if no output and no new bytes in watch_dir for stall_timeout seconds"""
    watch_dir = watch_dir or cwd
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    last_size = _dir_size(watch_dir)
    idle = 0
    while proc.poll() is None:
        ready, _, _ = select.select([proc.stdout], [], [], 1)
        if ready:
            print(f"   {proc.stdout.readline()}", end="")
            idle = 0
            continue

        size = _dir_size(watch_dir)
        idle = 0 if size != last_size else idle + 1
        last_size = size
        if idle > stall_timeout:
            proc.kill()
            raise subprocess.TimeoutExpired(cmd, stall_timeout)

    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
###########################

def clone_model(model_name, repo_url, revision, target_dir):
    """Clone model using git.

    - Check if target_dir already exists and is already checked out at 'revision'.
    - Otherwise clones/fetches from repo_url, bounded by a timeout of {stall_timeout} seconds
      so a missing connection fails.
    """
    if os.path.isdir(target_dir) and _checked_out_locally(target_dir, revision):
        print(f"   Found local files for model {model_name} from {redact_url(repo_url)} (revision: {revision})")
        return

    print(f"   Pulling model {model_name} from {redact_url(repo_url)} with revision: {revision}")
    try:
        if not os.path.isdir(target_dir):
            _run_unless_stalled(["git", "clone", "--progress", repo_url, target_dir], watch_dir=target_dir) # bounds clone/fetch

        print(f"   Checking out revision: {revision}")
        _run_unless_stalled(["git", "fetch", "--all", "--tags", "--progress"], cwd=target_dir) # bounds clone/fetch
        subprocess.run(["git", "checkout", revision], cwd=target_dir, check=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
        raise RuntimeError(
            f"Could not clone/fetch model repo {redact_url(repo_url)} at revision {revision} "
        ) from e


def cleanup_output(output_file):
    """Remove predictions from output directory if ingestion fails"""
    if os.path.exists(output_file):
        os.remove(output_file)
        print(f"   Removed predictions.json to prevent scoring")


MAX_RUNS = 5  # maximum number of seeds/runs a submission may request

# What the shared task itself is called, fixed by the organizers (same for
# every participant), as opposed to the participant's own system name below.
EVALUATION_NAME = "CLEF_eHealth_2027_Task2_CRF_filling"
EVALUATION_DESCRIPTION = "Case report form filling from clinical documents"

# Each phase of the competition is one language and has its own input data. This file,
# placed by the organizers beside the documents, says which language it is.
LANGUAGE_FILE = "language.txt"
LANGUAGES = ("fr", "it", "en", "de")

# The documents of these languages, test set included, are public. So participants can run their
# system themselves and submit its predictions instead of model.py, and the log is shown in the
# final phase too. Elsewhere, only model.py is accepted and the final-phase log is hidden.
PUBLIC_LANGUAGES = ("it", "en")
PREDICTION_FILES = ("predictions.json", "predictions.jsonl")


def default_system_name():
    return f"CRF_{datetime.now().strftime('%Y%m%d_%H%M')}"


def check_no_extra_files(directory, authorized_files, step_label, output_file=None):
    """Fail ingestion if 'directory' contains files outside 'authorized_files'."""
    files = [
        f
        for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f not in authorized_files
    ]
    if files:
        print(f"   ERROR: Additional file(s) found ({step_label}): {files}")
        if output_file is not None:
            cleanup_output(output_file)
        sys.exit(1)


def read_language(input_dir):
    """Language of the input data, from the file the organizers put beside the documents."""
    language_file = os.path.join(input_dir, LANGUAGE_FILE)
    if not os.path.isfile(language_file):
        print(f"   ERROR: {LANGUAGE_FILE} not found in {input_dir}. Please contact the organizers.")
        sys.exit(1)
    with open(language_file, "r", encoding="utf-8") as f:
        language = f.read().strip().lower()
    if language not in LANGUAGES:
        print(
            f"   ERROR: {LANGUAGE_FILE} contains '{language}', expected one of {LANGUAGES}. "
            f"Please contact the organizers."
        )
        sys.exit(1)
    return language

PHASE_FILE = "phase.txt"  # beside the data: "test_phase" or "final_phase"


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


def input_document_names(input_dir):
    """Name (filename without extension) of every input document. This is the
    canonical document identity used throughout ingestion: predictions are
    matched to reference documents by this name at scoring time."""
    return sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(input_dir)
        if f.endswith(".txt") and f not in (LANGUAGE_FILE, PHASE_FILE)
    )


def read_input_texts(input_dir, document_names):
    """Read each input document's text, in the same order as 'document_names'."""
    texts = []
    for document_name in document_names:
        with open(os.path.join(input_dir, f"{document_name}.txt"), "r", encoding="utf-8", newline="") as f:
            texts.append(f.read())
    return texts


def load_run_seeds(model):
    """Read the participant-declared seed list off the model instance.

    The list itself is the participant's choice (they know what seeds they
    validated against); ingestion only validates its shape and caps its size
    so a submission cannot request an unbounded number of runs.
    """
    seeds = getattr(model, "SEEDS", [None])
    if not isinstance(seeds, (list, tuple)) or len(seeds) == 0:
        print(f"   ERROR: Model.SEEDS must be a non-empty list, found: {seeds!r}")
        sys.exit(1)

    # De-duplicate while preserving order
    deduped = []
    for seed in seeds:
        if seed not in deduped:
            deduped.append(seed)

    if len(deduped) > MAX_RUNS:
        print(
            f"   ERROR: Model.SEEDS declares {len(deduped)} runs, "
            f"which exceeds the maximum of {MAX_RUNS} allowed runs."
        )
        sys.exit(1)

    return deduped


def run_one_prediction(model, document_names, texts, run_json_dir, submission_dir, seed):
    """Run a single, timed prediction pass for one seed.

    model.predict(document_names, texts) returns one document per input
    document, in the format of the datasets and keyed by document name (order
    doesn't matter). Ingestion times the call, checks the returned dict's key
    set exactly matches document_names (guards against a missing, extra, or
    misnamed document silently pairing with the wrong reference document
    downstream), verifies each document's text actually matches the input text
    it was predicted on, and writes each one to
    run_json_dir/<document_name>.json for the record. The wall-clock runtime
    and run count are measured/controlled here, not self-reported by model.py.
    run_json_dir is specific to this run and is kept afterwards (it is not
    scratch space): the submitted predictions are a real output.
    """
    model.set_seed(seed)

    start_time = time.perf_counter()
    results = model.predict(document_names, texts)
    runtime = time.perf_counter() - start_time

    check_no_extra_files(
        submission_dir,
        authorized_files=["model.py"],
        step_label="submission directory after run",
    )

    return runtime, check_documents(results, document_names, texts, run_json_dir, source="predict()")


def check_documents(results, document_names, texts, run_json_dir, source):
    """Check the documents of one run, returned by predict() or read from a predictions file,
    write each one to run_json_dir/<document_name>.json, and return their CRF by name.

    'source' names where the documents come from, for the error messages."""
    os.makedirs(run_json_dir)
    text_by_name = dict(zip(document_names, texts))

    if not isinstance(results, dict):
        print(f"   ERROR: {source} must give a dict of document name to document, got {type(results)}")
        sys.exit(1)

    expected_names = set(document_names)
    returned_names = set(results.keys())
    missing = expected_names - returned_names
    extra = returned_names - expected_names
    if missing or extra:
        print(
            f"   ERROR: {source} must give exactly one document per input document "
            f"(missing: {sorted(missing)}, extra: {sorted(extra)})"
        )
        sys.exit(1)

    content = {}
    for document_name, result in results.items():
        try:
            crf = document_parser.parse_document(document_name, result, text_by_name[document_name])
        except ValueError as e:
            print(f"   ERROR: invalid document '{document_name}': {e}")
            sys.exit(1)

        document = {"text": text_by_name[document_name], "id": document_name, "crf": crf}
        with open(os.path.join(run_json_dir, f"{document_name}.json"), "w", encoding="utf-8") as f:
            json.dump(document, f, indent=2, ensure_ascii=False)

        content[document_name] = crf

    return content


def load_predictions_file(path):
    """Documents of a predictions file, by document name. The file holds, in JSON, either a
    dict of document name to document (what predict() returns) or a list of documents with
    their 'id', or the same documents in JSON Lines, one per line (what Dataset.to_json() writes).

    Raises ValueError, with a message for the participant, when the file can't be read."""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        try:
            data = [json.loads(line) for line in content.splitlines() if line.strip()]
        except json.JSONDecodeError as e:
            raise ValueError(f"neither JSON nor JSON Lines ({e})") from None

    if isinstance(data, dict):
        return data
    if not isinstance(data, list):
        raise ValueError(f"expected a dict or a list of documents, got {type(data).__name__}")

    documents = {}
    for index, document in enumerate(data):
        if not isinstance(document, dict) or document.get("id") is None:
            raise ValueError(f"document {index}: in a list, every document needs its 'id'")
        name = str(document["id"])
        if name in documents:
            raise ValueError(f"document '{name}' appears twice")
        documents[name] = document
    return documents


def read_predictions_file(path, document_names, texts, json_root_dir):
    """Read the predictions file submitted instead of model.py: a single run, with no runtime,
    since the predictions were not made on the platform."""
    file_name = os.path.basename(path)
    try:
        results = load_predictions_file(path)
    except ValueError as e:
        print(f"   ERROR: {file_name}: {e}")
        sys.exit(1)

    # The text can be left out of a file: the document name is enough to find it
    text_by_name = dict(zip(document_names, texts))
    for document_name, document in results.items():
        if isinstance(document, dict) and "text" not in document and document_name in text_by_name:
            document["text"] = text_by_name[document_name]

    run_json_dir = os.path.join(json_root_dir, "run_1")
    content = check_documents(results, document_names, texts, run_json_dir, source=file_name)
    print(f"   {len(content)} documents read from {file_name}")

    run = {"Description": f"Predictions file ({file_name})", "Content": content, "runtime": None}
    return default_system_name(), f"Predictions submitted in {file_name}", [run]


def run_model(document_names, texts, json_root_dir):
    """Run the submitted model.py: one timed predict() call per seed."""
    from model import Model

    model_name_or_path = os.environ.get("MODEL_NAME_OR_PATH", "")
    if is_git_url(model_name_or_path):
        revision = os.environ.get("MODEL_GIT_REF", "main")
        repo_slug = model_name_or_path.rstrip("/").rsplit("/", 1)[-1]
        repo_slug = repo_slug[: -len(".git")] if repo_slug.endswith(".git") else repo_slug
        target_dir = os.path.join(model_cache_dir, repo_slug)
        try:
            clone_model(repo_slug, model_name_or_path, revision, target_dir)
        except RuntimeError as e:
            print(f"   ERROR: {e}")
            sys.exit(1)
        os.environ["MODEL_NAME_OR_PATH"] = target_dir

    model = Model()

    seeds = load_run_seeds(model)
    print(f"   Runs requested: {len(seeds)} (seeds={seeds})")

    system_name = getattr(model, "SYSTEM_NAME", None) or default_system_name()
    system_description = getattr(model, "SYSTEM_DESCRIPTION", None) or f"Model: {redact_url(model_name_or_path)}"

    # Ingestion controls how many runs happen and counts how
    # long each one took: it calls predict() once per seed and times each
    # call itself.
    runs = []
    for run_index, seed in enumerate(seeds, start=1):
        print(f"\n   Run {run_index}/{len(seeds)} (seed={seed})")
        run_json_dir = os.path.join(json_root_dir, f"run_{run_index}")
        runtime, content = run_one_prediction(model, document_names, texts, run_json_dir, submission_dir, seed)
        print(f"   Run {run_index}/{len(seeds)} completed in {runtime:.4f}s")

        runs.append(
            {
                "Description": f"Prediction run {run_index}" + (f" (seed={seed})" if seed is not None else ""),
                "Content": content,
                "runtime": runtime,
            }
        )
    return system_name, system_description, runs


def main():
    """The ingestion program."""
    print_bar()
    print("INGESTION PROGRAM")
    print_bar()

    # The phase decides the language: its input data says which one it is. The variable is
    # set before model.py is imported, so the same code can serve every language.
    language = read_language(input_dir)
    os.environ["CLEF_LANGUAGE"] = language

    # Check submitted files: model.py, or a predictions file where the documents are public
    print("\n1. Checking submitted files")
    submitted = sorted(
        f for f in os.listdir(submission_dir) if os.path.isfile(os.path.join(submission_dir, f))
    )
    accepted = ["model.py"] + (list(PREDICTION_FILES) if language in PUBLIC_LANGUAGES else [])
    if len(submitted) != 1 or submitted[0] not in accepted:
        print(f"   ERROR: the submission must contain a single file, {' or '.join(accepted)}. Found: {submitted}")
        if set(submitted) & set(PREDICTION_FILES) and language not in PUBLIC_LANGUAGES:
            print(f"   A predictions file is accepted in {', '.join(PUBLIC_LANGUAGES)} only: submit model.py.")
        sys.exit(1)
    submitted_file = submitted[0]
    print(f"   Submitted file: {submitted_file}")

    output_file = os.path.join(output_dir, "predictions.json")
    # One subdirectory per run, kept alongside predictions.json.
    json_root_dir = os.path.join(output_dir, "json_predictions")
    if os.path.exists(json_root_dir):
        shutil.rmtree(json_root_dir)
    os.makedirs(json_root_dir)

    document_names = input_document_names(input_dir)
    texts = read_input_texts(input_dir, document_names)

    if submitted_file == "model.py":
        print("\n2. Running submitted code")
        print(f"   Language: {language} (CLEF_LANGUAGE={language})")
        system_name, system_description, runs = run_model(document_names, texts, json_root_dir)
    else:
        print("\n2. Reading submitted predictions")
        print(f"   Language: {language}")
        system_name, system_description, runs = read_predictions_file(
            os.path.join(submission_dir, submitted_file), document_names, texts, json_root_dir
        )

    # Build predictions.json once, combining every run with its
    # ingestion-measured runtime (None for a predictions file). This is the file the scoring
    # program reads.
    final_predictions = {
        "Evaluation": EVALUATION_NAME,
        "Description": EVALUATION_DESCRIPTION,
        "Language": language,
        "Systems": {
            system_name: {
                "Name": system_name,
                "Description": system_description,
                "Predictions": runs,
            }
        },
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_predictions, f, indent=2, ensure_ascii=False)

    # Check generated files in output directory
    print("\n3. Checking generated files in output directory")
    check_no_extra_files(
        output_dir,
        authorized_files=["model.py", "predictions.json", "__pycache__"],
        step_label="output directory",
        output_file=output_file,
    )
    print("   No additional file found")

    # Success
    print_bar()
    print("INGESTION COMPLETED SUCCESSFULLY")
    print_bar()


if __name__ == "__main__":
    if logs_hidden(input_dir):
        run_without_log(main)
    else:
        main()
