# Ingestion program

Checks the participant's `model.py`, runs it on the documents of the phase, and writes the `predictions.json` read by the scoring program.

- `ingestion.py`: main program
- `document_parser.py`: checks the returned documents and extracts their spans

## Steps

1. **Check the submission**: only `model.py` is allowed.
2. **Read the language** in `language.txt`, beside the input documents, and set `CLEF_LANGUAGE` before `model.py` is imported. The organizers put this file with the data of each phase, so the language always follows the phase.
3. **Get the model**: if `MODEL_NAME_OR_PATH` is a git URL, clone it at `MODEL_GIT_REF`.
4. **Read the documents**: every `.txt` of the input data except `language.txt` and `phase.txt`. The document name is the file name without extension.
5. **Run**: create `Model()` once, then for each seed of `Model.SEEDS` (`MAX_RUNS` at most) call `set_seed(seed)` and `predict(document_names, texts)`, and measure the duration.
6. **Check the returned documents**: exactly the requested names, unchanged text, valid offsets.
7. **Write the output**: `predictions.json` with all runs, and a copy of the documents of each run in `json_predictions/run_<i>/`.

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
