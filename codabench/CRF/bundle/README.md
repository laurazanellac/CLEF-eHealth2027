# Codabench bundle - CLEF eHealth 2027, Task 2: CRF filling

Bundle of the [CLEF eHealth 2027](https://clef-ehealth2027.lisn.upsaclay.fr) Task 2 competition. It covers the four languages of the task, in two phases, a test phase on the development sets and a final phase on the test sets, with one leaderboard per language in each. Participants submit code (`model.py`), or in Italian and English, whose documents are public, a predictions file instead.

It is adapted from the PARTAGES CU5b bundle. In French the metrics are the same, and so are the scores. The ranking metric, the format of the data, the other languages and the documentation are the ones of CLEF eHealth.

## Structure

```
CRF/
├── build_bundle.py          # puts the official data in the bundle and builds the zips
├── run_local_pipeline.py    # runs ingestion and scoring locally, for one language
├── test_kit/                # model.py for the organizers' tests (not in the zips)
├── dockerfile/              # Docker image of the submissions
├── dist/                    # zips (built)
├── venv_crf/                # Python environment of the local tests (not in the zips)
└── bundle/
    ├── competition.yaml
    ├── test_phase/<fr|it|en|de>/   # development sets
    │   ├── input_data/             # <id>.txt + language.txt + phase.txt
    │   └── reference_data/         # <id>.json + language.txt + phase.txt
    ├── final_phase/<fr|it|en|de>/  # test sets, same structure
    ├── ingestion_program/   # runs model.py, writes predictions.json
    ├── scoring_program/     # computes the scores and the report
    │   └── schemas.py       # items and values of each language
    ├── pages/               # pages of the competition
    ├── starting_kit_FR/     # French baseline
    └── starting_kit_FR_LLM/ # fine-tuned LLM, French
```

The programs are the same for every language. Only the data change.

## Data

| Language | Dataset |
|---|---|
| `fr` | [PARHAF-CRF_filling-FR](https://huggingface.co/datasets/CLEF-eHealth/PARHAF-CRF_filling-FR) |
| `it` | [eCREAM-CRF_filling-IT](https://huggingface.co/datasets/CLEF-eHealth/eCREAM-CRF_filling-IT) |
| `en` | [eCREAM-CRF_filling-EN](https://huggingface.co/datasets/CLEF-eHealth/eCREAM-CRF_filling-EN) |
| `de` | [GraSCCo-CRF_filling-DE](https://huggingface.co/datasets/CLEF-eHealth/GraSCCo-CRF_filling-DE) |

`build_bundle.py` reads a dataset from the `data/` folder of the project if it is there, and from Hugging Face otherwise. The reference files have the format of the datasets: `{"text", "id", "crf"}`.

| Phase | Folder | Split |
|---|---|---|
| Test phase | `test_phase/` | development set |
| Final phase | `final_phase/` | test set |

**`final_phase/` currently holds the development sets too.** When the test sets are ready, set `"final_phase": "test"` in `PHASES` (`build_bundle.py`) and run `python build_bundle.py --phases final_phase`. The German test set stays at TUM (see below).

## How the language is known

`language.txt` contains the language code (`fr`, `it`, `en` or `de`). Codabench gives each phase its own data, and this file comes with it:

- the ingestion program reads it and sets `CLEF_LANGUAGE` for `model.py`;
- the scoring program reads it and selects the items and values in `schemas.py`.

Scoring stops if the predictions and the references are not in the same language.

`phase.txt` contains the phase (`test_phase` or `final_phase`). In the final phase, the logs of the ingestion and scoring programs only say whether they succeeded: the participants' code can read the test documents, and could otherwise print them. Italian and English are the exception (`PUBLIC_LANGUAGES` in `ingestion.py` and `scoring.py`): their test documents are public, so their logs are complete in both phases. Without this file, the logs are complete. The detailed results are shown in both phases.

## Build and test

Run the scripts in a Python environment named `venv_crf`, created in `CRF/`. `build_bundle.py` leaves out any folder of that name, so the environment never ends up in the zips. `bundle/requirements.txt` has the versions of the Docker image `lauzanella/clef-ehealth2027-crf:v1`.

```bash
python -m venv venv_crf
source venv_crf/bin/activate
pip install -r bundle/requirements.txt
```

### Get the data

The data of the phases (`bundle/test_phase/`, `bundle/final_phase/`) is not in the git repository: the test sets are private (eCREAM) or must stay at TUM (GeMTeX). `build_bundle.py` downloads it from the Hugging Face datasets listed above, or takes it from the `data/` folder of the project when a dataset is there. Log in first with an account that has access to the CLEF-eHealth organization:

```bash
hf auth login
python build_bundle.py                                   # data of both phases and all languages + zips
python build_bundle.py --phases test_phase               # one phase
python build_bundle.py --languages fr de                 # some languages
python build_bundle.py --zip-only                        # zips only, after a change in the programs or pages
```

### Run the tests

`run_local_pipeline.py` runs the ingestion and the scoring of one language and phase, as Codabench does. The results go to `local_run/<phase>/<language>/`, and the report to `scoring_output/detailed_results.html`.

```bash
python run_local_pipeline.py --language fr                          # starting_kit_FR, test phase
python run_local_pipeline.py --language fr --phase final_phase      # starting_kit_FR, final phase
python run_local_pipeline.py --language de --model path/to/model.py # any model.py
```

`test_kit/model.py` (not in the zips) is a test kit for the organizers. It returns the reference annotations of the development set, downloaded from Hugging Face, with errors in 30% of the documents, so that every table and chart of the report is filled. It works for every language:

```bash
for language in fr it en de; do
    python run_local_pipeline.py --language $language --model test_kit/model.py
done
```

With `ERROR_RATE = 0` in `test_kit/model.py`, every score must be 1. It knows the development set only, so it gives meaningful scores in the final phase only while that phase holds the development sets.

## Add the starting kit of a language

Only the French one is there. For Italian, English and German:

1. Add the folder `bundle/starting_kit_<FR|IT|EN|DE>/`, with a `model.py` and a `README.md`, as in `starting_kit_FR/`.
2. Uncomment its `starting_kit` line in `competition.yaml`.
3. Test it with `python run_local_pipeline.py --language <fr|it|en|de>`, then run `python build_bundle.py --zip-only`.

## Install on Codabench

1. Upload `dist/bundle_CRF.zip`.
2. In the competition editor, open each phase, tick **"Parallel phase"** and set the real dates: the same for the four test phases, and the same for the four final phases. Codabench refuses overlapping phases in `competition.yaml`, so the dates in the bundle are placeholders, one week after the other.
3. Submit the starting kit of each language to its phases to check them.

### Data that cannot leave its site (GeMTeX)

The German test documents stay at TUM. Submissions then run on a compute worker at TUM, through its own queue, and the programs read the data mounted there:

| Content | Path in the container |
|---|---|
| Input documents, `language.txt` and `phase.txt` | `/app/data` |
| References, `language.txt` and `phase.txt` | `/app/reference` |

`language.txt` holds `de`. `phase.txt` holds `final_phase`: without it, the programs write their full log, and the test documents could appear in it.

`build_bundle.py` builds the two programs to use in that case: `dist/ingestion_program_local_data.zip` and `dist/scoring_program_local_data.zip`.

## Evaluation

| Language | Evaluated | Metrics |
|---|---|---|
| All | Values of the items | **Micro-F1 (ranking)**, micro-precision, micro-recall, accuracy |
| French | Justification (`supporting_text`), only when the system gives some | Token F1, Token IoU, accuracy, exact match, joint scores |

Two evaluators share the loading and the alignment of the documents (`scoring_program/evaluator.py`):

- `ResponseToTreatmentEvaluator` (French): the PARTAGES CU5b metrics. One class per document, every document counts, so the micro-F1 is the accuracy.
- `ItemEvaluator` (German, Italian, English): an item that both the reference and the system leave without information (`not available`, `unknown`) is not counted. 

The ranking uses run 1. When a submission has several runs, the report also shows their mean and standard deviation. The "Evaluation" page of the competition has the definitions.

The leaderboard columns are keys of `scores.json`. The ones on the justification are missing from it, and empty on the leaderboard, in the other languages and for the systems that give none.

## Maintenance

- **Items and values of a language**: `SCHEMAS` in `scoring_program/schemas.py`. Scoring writes a warning when the references contain an item or a value that is not listed. An item that is not listed is ignored.
- **Number of runs**: `MAX_RUNS` in `ingestion_program/ingestion.py`.
