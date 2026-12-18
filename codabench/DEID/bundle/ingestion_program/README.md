# Ingestion program

Checks the participant's `model.py`, runs it on the documents of the phase, and writes the `predictions.json` read by the scoring program. In the languages of `PUBLIC_LANGUAGES` (Italian and English, whose documents are public), the participant can submit a predictions file instead, which goes through the same checks, and the log is shown in the final phase too.

- `ingestion.py`: main program
- `document_parser.py`: checks the returned documents and extracts their spans

## Steps

1. **Read the language** in `language.txt`, beside the input documents, and set `CLEF_LANGUAGE` before `model.py` is imported. The organizers put this file with the data of each phase, so the language always follows the phase.
2. **Check the submission**: a single file, `model.py`, or in Italian and English `predictions.json` or `predictions.jsonl`.
3. **Read the documents**: every `.txt` of the input data except `language.txt` and `phase.txt`. The document name is the file name without extension.
4. With `model.py`:
   1. **Get the model**: if `MODEL_NAME_OR_PATH` is a git URL, clone it at `MODEL_GIT_REF`.
   2. **Run**: create `Model()` once, then for each seed of `Model.SEEDS` (`MAX_RUNS` at most) call `set_seed(seed)` and `predict(document_names, texts)`, and measure the duration.

   With a predictions file: **read it** as a dict of document name to document, a list of documents with their `id`, or JSON Lines. A missing `text` is taken from the input. It is a single run, with a `runtime` of `null`: the scoring program then leaves the runtime out of the scores.
5. **Check the documents**: exactly the requested names, unchanged text, valid offsets.
6. **Write the output**: `predictions.json` with all runs, and a copy of the documents of each run in `json_predictions/run_<i>/`.

On any error the program stops with exit code 1 and a message, and no score is computed.

## Output

```json
{
  "Evaluation": "CLEF_eHealth_2027_Task1_De-identification",
  "Description": "De-identification of clinical documents",
  "Language": "de",
  "Systems": {
    "MyModel": {
      "Name": "MyModel",
      "Description": "...",
      "Predictions": [
        {
          "Description": "Prediction run 1 (seed=13)",
          "Content": {
            "Albers": [
              {"pii_type_category": "NAME", "pii_type_detail": "NAME_PATIENT", "begin": 89, "end": 106, "text": "Heike Scheugraber"}
            ]
          },
          "runtime": 0.42
        }
      ]
    }
  }
}
```

## Data that stays on a compute worker

`input_dir` is `/app/input_data/` when Codabench provides the data, and `/app/data/` when the data is mounted on the compute worker. `build_bundle.py` builds the second version (`dist/ingestion_program_local_data.zip`). In both cases `language.txt` must be beside the documents.
