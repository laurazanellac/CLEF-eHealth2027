# CLEF eHealth 2027 - Task 1: De-identification

[CLEF eHealth](https://clef-ehealth2027.lisn.upsaclay.fr) is an evaluation lab of the Conference and Labs of the Evaluation Forum (CLEF) that runs shared tasks on health-related text. This competition is **Task 1** of the 2027 lab. It is organized with the PARTAGES, eCREAM and GeMTeX projects.

## The task

Clinical documents can only be shared once the information that identifies people has been removed or replaced. Given the text of a clinical document, your system finds the **spans of personally identifiable information (PII)** and gives each one its category: names, dates, places, phone numbers, etc.

## Phases

| Phase | Data | Purpose |
|---|---|---|
| **Test phase** | development sets | try your system and the submission format |
| **Final phase** | test sets | official ranking |

The development sets are public, so the scores of the test phase are only a check. The ranking of the task is the one of the final phase.

## One sub-phase per language

| Language | Data | `CLEF_LANGUAGE` |
|---|---|---|
| French | PARHAF | `fr` |
| Italian | eCREAM | `it` |
| English | eCREAM | `en` |
| German | GraSCCo / GeMTeX | `de` |

Each phase has one sub-phase per language, each with its **own leaderboard**. You can take part in one language or in several.

> **Choose the phase before you submit.** The "My Submissions" tab has one button per phase and language ("Test phase - French", "Final phase - French", ...), and one of them is already selected when you open the page. Check that it is the one you want. To be evaluated on several languages, submit once in each.

The metrics are the same in every language. The categories are not: each dataset has its own (see the **"Data"** page).

## How it works

1. You submit a zip that contains your code, in a single file named `model.py`.
2. The platform runs it on the documents of the phase you chose. The environment variable `CLEF_LANGUAGE` tells your code which language it is, so you can submit the same `model.py` everywhere.
3. The predictions are scored. You get a detailed report and a line on the leaderboard of that language.

In **Italian and English**, the documents are public: you can also run your system yourself and submit its predictions, in a single file named `predictions.json`, instead of `model.py`.

Your code returns its predictions in the **format of the datasets**. For example, for the German document `Albers`:

```json
{
  "id": "Albers",
  "text": "Werte Frau Kollegin, werter geehrter Herr Kollege! ...",
  "spans": [
    {"pii_type_category": "NAME", "pii_type_detail": "NAME_PATIENT", "begin": 89, "end": 106, "text": "Heike Scheugraber"},
    {"pii_type_category": "DATE", "pii_type_detail": "DATE_BIRTH", "begin": 110, "end": 119, "text": "23.5.1998"}
  ]
}
```

The **"Submission Format"** page has the details, and the French starting kit a working `model.py`.

## Evaluation

Systems are evaluated at three levels: **token**, **entity** and **document**. The ranking uses the **entity-level micro-F1** (see the **"Evaluation"** page).

## Links

- [CLEF eHealth 2027 website](https://clef-ehealth2027.lisn.upsaclay.fr)
- [Task 1 page](https://clef-ehealth2027.lisn.upsaclay.fr/task1)
- [Datasets on Hugging Face](https://huggingface.co/collections/CLEF-eHealth/ehealth-2027)
- [Organizers](https://clef-ehealth2027.lisn.upsaclay.fr/committees)
