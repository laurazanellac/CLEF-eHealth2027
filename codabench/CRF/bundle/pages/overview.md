# CLEF eHealth 2027 - Task 2: CRF filling

[CLEF eHealth](https://clef-ehealth2027.lisn.upsaclay.fr) is an evaluation lab of the Conference and Labs of the Evaluation Forum (CLEF) that runs shared tasks on clinical text. This competition is **Task 2** of the 2027 lab. It is organized with the PARTAGES, eCREAM and GeMTeX projects.

## The task

A **case report form (CRF)** is a list of items that clinical studies collect for each patient: a vital sign, a diagnosis, an exam, the response to a treatment. Given the text of a clinical document, your system **fills each item of the CRF with one of its valid values**, or says that the document gives no information about it.

## Phases

| Phase | Data | Purpose |
|---|---|---|
| **Test phase** | development sets | try your system and the submission format |
| **Final phase** | test sets | official ranking |

The development sets are public, so the scores of the test phase are only a check. The ranking of the task is the one of the final phase.

## One sub-phase per language

| Language | Data | Items of the CRF | `CLEF_LANGUAGE` |
|---|---|---|---|
| French | PARHAF | 1: response to oncology treatment | `fr` |
| Italian | eCREAM | 9: vital signs, history, exams | `it` |
| English | eCREAM | 9: the same as in Italian | `en` |
| German | GraSCCo / GeMTeX | 19: symptoms, diagnoses, diagnostics | `de` |

Each phase has one sub-phase per language, each with its **own leaderboard**. You can take part in one language or in several.

> **Choose the phase before you submit.** The "My Submissions" tab has one button per phase and language ("Test phase - French", "Final phase - French", ...), and one of them is already selected when you open the page. Check that it is the one you want. To be evaluated on several languages, submit once in each.

The **"Data"** page lists the items and their values.

## How it works

1. You submit a zip that contains your code, in a single file named `model.py`.
2. The platform runs it on the documents of the phase you chose. The environment variable `CLEF_LANGUAGE` tells your code which language it is, so you can submit the same `model.py` everywhere.
3. The predictions are scored. You get a detailed report and a line on the leaderboard of that language.

In **Italian and English**, the documents are public: you can also run your system yourself and submit its predictions, in a single file named `predictions.json`, instead of `model.py`.

Your code returns its predictions in the **format of the datasets**. For example, in French:

```json
{
  "id": "doc_1",
  "text": "[...] Le scanner montre une réponse partielle avec diminution de 37% de la lésion.",
  "crf": {
    "crf_item": [
      {
        "item": "response to treatment",
        "value": "ReponsePartielle",
        "supporting_text": "réponse partielle avec diminution de 37% de la lésion"
      }
    ]
  }
}
```

The **"Submission Format"** page has the details, and the French starting kit a working `model.py`.

## Evaluation

The ranking uses the **micro-F1** on the values of the items; micro-precision, micro-recall and accuracy are reported next to it. In French, you can also give the passage that supports the value. It is evaluated separately and doesn't affect the ranking (see the **"Evaluation"** page).

## Links

- [CLEF eHealth 2027 website](https://clef-ehealth2027.lisn.upsaclay.fr)
- [Task 2 page](https://clef-ehealth2027.lisn.upsaclay.fr/task2)
- [Datasets on Hugging Face](https://huggingface.co/collections/CLEF-eHealth/ehealth-2027)
- [Organizers](https://clef-ehealth2027.lisn.upsaclay.fr/committees)
