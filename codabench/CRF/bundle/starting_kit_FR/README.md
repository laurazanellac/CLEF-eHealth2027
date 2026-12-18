# Starting kit (French) - CLEF eHealth 2027, Task 2

`model.py` is a working submission for the **French phase**. It predicts the class with TF-IDF + logistic regression, trained on the train split of [PARHAF-CRF_filling-FR](https://huggingface.co/datasets/CLEF-eHealth/PARHAF-CRF_filling-FR) when the submission starts. The supporting text is the sentence with the most keywords of the predicted class.

## Use your own model

Write your own `predict()`. It receives the document names and texts, and returns one document per name, in the format of the datasets:

```python
{"id": name, "text": text, "crf": {
    "crf_item": [{"item": "response to treatment", "value": "ReponsePartielle", "supporting_text": "..."}]
}}
```

`supporting_text` is optional. It is evaluated separately and doesn't affect the ranking.

A second example, `starting_kit_FR_LLM/`, uses a fine-tuned LLM.

## Submit

```bash
zip submission.zip model.py
```

On Codabench, open "My Submissions", **select the French phase**, then upload `submission.zip`.

## Files

- `model.py`: the baseline
- `predictions_example.json`: what the platform builds from the returned documents and gives to the scoring program. You don't have to write this file.

The "Submission Format" page of the competition has the full description.
