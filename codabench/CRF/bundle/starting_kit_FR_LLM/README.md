# Starting kit (LLM, French) - CLEF eHealth 2027, Task 2

`model.py` fills the French CRF with [`zanellac/qwen2.5-1.5b-CU5B-response-to-treatment`](https://huggingface.co/zanellac/qwen2.5-1.5b-CU5B-response-to-treatment), a `Qwen2.5-1.5B-Instruct` fine-tuned with LoRA in the PARTAGES project. It is for the **French phase only**. `starting_kit_FR/` has a simpler baseline.

## How it works

1. The document is put in a chat prompt, with the six classes, the expected JSON answer and one example.
2. The model generates the class and the supporting passage. Generation is deterministic, so there is a single run.
3. The answer is parsed. If it can't be, the class is `NonApplicable`, without passage.
4. The passage is kept only if it is in the text of the document.

## Use another model

`MODEL_NAME_OR_PATH` is the URL of a git repository, a Hugging Face id or a local path, and `MODEL_GIT_REF` a branch, tag or commit. The platform clones a git URL before it loads the model:

```python
os.environ.setdefault("MODEL_NAME_OR_PATH", "https://huggingface.co/zanellac/qwen2.5-1.5b-CU5B-response-to-treatment")
os.environ.setdefault("MODEL_GIT_REF", "main")
```

## Submit

```bash
zip submission.zip model.py
```

On Codabench, open "My Submissions", **select the French phase**, then upload `submission.zip`.
