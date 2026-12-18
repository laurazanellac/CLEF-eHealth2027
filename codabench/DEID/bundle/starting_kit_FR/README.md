# Starting kit (French) - CLEF eHealth 2027, Task 1

`model.py` is a working submission for the **French phase**. It runs a [CamemBERT](https://huggingface.co/zanellac/camembert-parhaf-ner-pseudo) fine-tuned for the task.

## Use your own model

**A fine-tuned token classification model** whose labels are the categories of the dataset: change `MODEL_NAME_OR_PATH` in `model.py`. It is the URL of a git repository, a Hugging Face id or a local path.

**Anything else**: write your own `predict()`. It receives the document names and texts, and returns one document per name, in the format of the datasets:

```python
{"id": name, "text": text, "spans": [
    {"pii_type_category": "IDENTIFYING_DATE", "pii_type_detail": "", "begin": 110, "end": 119, "text": "23.5.1998"}
]}
```

`build_span()` builds a span from its offsets. The detailed type is optional and doesn't affect the ranking.

## Submit

```bash
zip submission.zip model.py
```

On Codabench, open "My Submissions", **select the French phase**, then upload `submission.zip`.

## Files

- `model.py`: the baseline
- `predictions_example.json`: what the platform builds from the returned documents and gives to the scoring program. You don't have to write this file.

The "Submission Format" page of the competition has the full description.
