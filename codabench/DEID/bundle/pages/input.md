# Submission format

## What to submit

A zip that contains a single file:

- **In every language**, your code, named `model.py`. The platform runs it on the documents of the phase.
- **In Italian and English**, your predictions instead, named `predictions.json`. These documents are public, so you can run your system on your own machine and submit its output (see **"Submitting predictions (Italian and English)"** below).

```bash
zip submission.zip model.py          # or, in Italian and English: zip submission.zip predictions.json
```

Choose the phase (test or final) and the language you want to be evaluated on, then upload the zip. To be evaluated on several languages, submit once for each language. A `model.py` can be the same zip everywhere.

## Interface of `model.py`

```python
class Model:
    SEEDS = [13, 1, 41]            # optional, [None] by default: a single run
    SYSTEM_NAME = "MyModel"        # optional, shown in the report
    SYSTEM_DESCRIPTION = "..."     # optional

    def __init__(self):
        """Load your model."""

    def set_seed(self, seed):
        """Called before each predict() call, once per seed."""

    def predict(self, document_names: list[str], texts: list[str]) -> dict[str, dict]:
        """Return one document per input document, keyed by document name.

        document_names and texts are parallel: texts[i] is the text of document_names[i].
        """
```

The platform creates `Model()` once, then calls `predict()` with **all the documents of the phase**, once per seed. It measures the duration of each call.

## Knowing the language

The platform sets the environment variable `CLEF_LANGUAGE` to `fr`, `it`, `en` or `de` before it loads `model.py`. You don't have to set it, it comes from the phase you submit to:

```python
import os

LANGUAGE = os.environ["CLEF_LANGUAGE"]
MODELS = {"fr": "my-org/my-french-model", "it": "my-org/my-italian-model"}


class Model:
    def __init__(self):
        self.model = load(MODELS[LANGUAGE])
```

## What `predict()` returns

A dict with one entry per document name. Each value has the **format of the datasets**:

```python
{
    "CARDIOLOGIE-00074_CRH": {
        "id": "CARDIOLOGIE-00074_CRH",
        "text": "Le patient Jean Dupont est né le 10/06/2025.",
        "spans": [
            {"pii_type_category": "FIRST_NAME", "pii_type_detail": "PATIENT", "begin": 11, "end": 15, "text": "Jean"},
            {"pii_type_category": "LAST_NAME", "pii_type_detail": "PATIENT", "begin": 16, "end": 22, "text": "Dupont"},
            {"pii_type_category": "PATIENT_BIRTHDATE", "pii_type_detail": "", "begin": 33, "end": 43, "text": "10/06/2025"},
        ],
    },
    # ... one entry per document
}
```

| Field | Required | Description |
|---|---|---|
| `text` | yes | Text of the document, unchanged |
| `spans` | yes | List of spans, `[]` when you find none |
| `id` | no | Name of the document |
| `pii_type_category` | yes | Category, from the list of the language (see the **"Data"** page) |
| `begin`, `end` | yes | Character offsets, from 0, `end` excluded |
| `pii_type_detail` | no | Detailed type. It never affects the ranking |
| `text` (in a span) | no | The mention. The platform reads it from the offsets |

## Submitting predictions (Italian and English)

In the Italian and English phases, you can submit a file with the predictions of your system instead of `model.py`. It holds one document per document of the phase, in the **format of the datasets**, as `predict()` returns them above. Zip it alone:

```bash
zip submission.zip predictions.json
```

The file can contain:

- a list of documents, each with its `id`: the rows of the dataset split, with the spans found by your system;
- a dict of document `id` to document, as `predict()` returns;
- the same documents in JSON Lines, one per line, in a file named `predictions.jsonl` (what `Dataset.to_json()` writes).

The `text` of a document can be left out. If you keep it, it must be unchanged.

Predict the split of the phase: `dev` in the test phase, `test` in the final phase. Every document of the split must be in the file, and no other. For example, for the test phase in English:

```python
import json
from datasets import load_dataset

documents = load_dataset("CLEF-eHealth/eCREAM-de_identification-EN", split="dev").to_list()
for document in documents:
    document["spans"] = my_system(document["text"])  # [{"pii_type_category": ..., "begin": ..., "end": ...}, ...]

with open("predictions.json", "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False)
```

A file is a single run. Its runtime is not measured, so the "Inference Runtime" column stays blank.

## Checks

The submission fails, with a message in the log, if:

- the zip contains more than one file, or another file than `model.py` (or, in Italian and English, `predictions.json` or `predictions.jsonl`), or your code writes files beside it;
- `predict()`, or your predictions file, doesn't give exactly the documents of the phase;
- the `text` of a document differs from the input text;
- an offset is not an integer, or falls outside the text, or `end` is not greater than `begin`;
- a category has a BIO prefix (`B-DATE` instead of `DATE`);
- a detailed type is not in the list of its category.

A span without category, or with a category that is not in the list of the language, is ignored with a warning.

## Several runs

If your system is not deterministic, list several seeds in `SEEDS` (5 at most). The leaderboard uses the **first run**. The report also gives the mean and standard deviation over all runs.

## Environment

The code runs in the Docker image [`lauzanella/clef-ehealth2027-deid:v1`](https://hub.docker.com/r/lauzanella/clef-ehealth2027-deid) (Python 3.12, PyTorch, Transformers, spaCy, EDS-NLP, Unsloth, etc.).

If the environment variable `MODEL_NAME_OR_PATH` is the URL of a git repository when `model.py` is loaded, the platform clones it before it creates `Model()`, and replaces the variable with the path of the clone. The French starting kit shows how to use it.
