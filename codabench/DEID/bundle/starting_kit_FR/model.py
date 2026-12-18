import os
import random

# This system is for the French phase only
if os.environ.get("CLEF_LANGUAGE", "fr") != "fr":
    raise RuntimeError("This is the French starting kit. Submit it to the French phase.")

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Can be a Hugging Face hub repo id, a git repo URL or a local directory. The platform clones a
# git URL before creating Model(), and replaces the variable with the path of the clone.
os.environ.setdefault("MODEL_NAME_OR_PATH", "https://huggingface.co/zanellac/camembert-parhaf-ner-pseudo")
# Branch name, tag, or commit hash to check out when MODEL_NAME_OR_PATH is a git URL.
os.environ.setdefault("MODEL_GIT_REF", "main")


def seed_everything(seed):
    """Set random seeds for reproducible runs."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_span(text, begin, end, category, detail=""):
    """One span, in the format of the datasets, without the spaces around it."""
    begin += len(text[begin:end]) - len(text[begin:end].lstrip())
    end = begin + len(text[begin:end].rstrip())
    return {
        "pii_type_category": category,
        "pii_type_detail": detail,
        "begin": begin,
        "end": end,
        "text": text[begin:end],
    }


class NERBaseline:
    """Fine-tuned token classification model, whose labels are the categories of the dataset."""

    def __init__(self, model_name_or_path):
        import torch
        from transformers import pipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model: {model_name_or_path}")
        print(f"Device: {device}")
        self.pipe = pipeline("token-classification", model=model_name_or_path, device=device)

    def __call__(self, texts):
        predictions = self.pipe(texts, batch_size=2, aggregation_strategy="simple")
        return [
            [
                build_span(text, int(entity["start"]), int(entity["end"]), entity["entity_group"])
                for entity in entities
            ]
            for text, entities in zip(texts, predictions)
        ]


class Model:
    # Seeds to evaluate this submission with. This is your choice, pick
    # whatever seeds you validated your model against. The evaluation
    # platform calls predict once per seed listed here, in order, and
    # measures the runtime of each call. Use [None] for a single
    # deterministic run.
    SEEDS = [None]

    # Give your submission a name, this shows up in the report.
    # Optional, a default name is used if you leave it out.
    SYSTEM_NAME = "MyModel"
    SYSTEM_DESCRIPTION = "CamemBERT NER baseline"

    def __init__(self):
        """Initialize the model"""
        self.find_spans = NERBaseline(os.environ["MODEL_NAME_OR_PATH"])

    def set_seed(self, seed):
        """Called before each predict call, once per entry in SEEDS."""
        if seed is not None:
            seed_everything(seed)

    def predict(self, document_names, texts):
        """
        Generates predictions for one run.

        Args:
            document_names: name (id) of each document, parallel to texts.
                Your returned dict's keys must be exactly these names (that
                is how each prediction is matched to its document).
            texts: the document texts, in the same order as document_names.

        Returns:
            A dict of {document_name: document}, one entry per name in
            document_names, in any order. Each document has the format of the
            datasets: {"id", "text", "spans"}.
        """
        documents = {
            document_name: {"id": document_name, "text": text, "spans": spans}
            for document_name, text, spans in zip(document_names, texts, self.find_spans(texts))
        }
        print(f"Documents processed: {len(documents)}")
        print(f"Total entities predicted: {sum(len(d['spans']) for d in documents.values())}")
        return documents
