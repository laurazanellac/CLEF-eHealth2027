import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# This system is for the French phase only
if os.environ.get("CLEF_LANGUAGE", "fr") != "fr":
    raise RuntimeError("This model only fills the French CRF. Submit it to the French phase.")

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Can be a Hugging Face hub repo id, a git repo URL or a local directory.
os.environ.setdefault("MODEL_NAME_OR_PATH", "https://huggingface.co/zanellac/qwen2.5-1.5b-CU5B-response-to-treatment")

# Branch name, tag, or commit hash to check out when MODEL_NAME_OR_PATH is a git URL.
os.environ.setdefault("MODEL_GIT_REF", "main")

MAX_NEW_TOKENS = 200

RECIST_CLASSES = [
    "ReponseComplete",
    "ReponsePartielle",
    "MaladieStable",
    "MaladieProgressive",
    "NonDetermine",
    "NonApplicable",
]

# Used only if the model's output can't be parsed into a valid class at all.
FALLBACK_CLASS_NAME = "NonApplicable"

SYSTEM_PROMPT = f"""Tu es un assistant clinique spécialisé en oncologie. À partir d'un compte rendu de consultation, tu dois déterminer la classe de réponse RECIST du patient et extraire le passage du texte qui la justifie.

Classes possibles (exactement une des six) :
{chr(10).join(f"- {c}" for c in RECIST_CLASSES)}

Réponds uniquement avec un objet JSON strictement de la forme :
{{"class_name": "<une des six classes ci-dessus>", "context": "<extrait exact du texte source qui justifie la classe, ou une chaîne vide si aucun passage ne la justifie>"}}

Ne réponds rien d'autre que ce JSON."""

# Fixed one-shot exemplar. Same example used at fine-tuning time,
# not retrieved per-document.
ONE_SHOT_INPUT = (
    "Je vois ce jour en consultation Madame Denise Berlen après 3 premières cures de "
    "FOLFIRINOX néo-adjuvant dans le cadre de la prise en charge d'un cancer du pancréas "
    "borderline. [...] Sur le TDM TAP et l'IRM abdominale réalisée, il est mis en évidence "
    "une réponse partielle avec diminution de 37% de la lésion."
)
ONE_SHOT_OUTPUT = json.dumps(
    {"class_name": "ReponsePartielle", "context": "réponse partielle avec diminution de 37% de la lésion"},
    ensure_ascii=False,
)


def build_messages(text):
    """Chat messages for one document: system instructions + one-shot example + the report."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ONE_SHOT_INPUT},
        {"role": "assistant", "content": ONE_SHOT_OUTPUT},
        {"role": "user", "content": text},
    ]


def parse_response(generated_text):
    """Parse the model's JSON answer: strict JSON first, then a permissive regex
    fallback, then a safe default if nothing can be extracted. Same parsing used to
    evaluate the model at fine-tuning time, so scores here should match."""
    text = generated_text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)

    try:
        obj = json.loads(text)
        class_name = obj.get("class_name", "")
        context = obj.get("context", "")
        if class_name in RECIST_CLASSES and isinstance(context, str):
            return {"class_name": class_name, "context": context}
    except (json.JSONDecodeError, AttributeError):
        pass

    class_match = re.search(r'"class_name"\s*:\s*"([A-Z_]+)"', text)
    context_match = re.search(r'"context"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if class_match and class_match.group(1) in RECIST_CLASSES:
        context = context_match.group(1) if context_match else ""
        return {"class_name": class_match.group(1), "context": context}

    return {"class_name": FALLBACK_CLASS_NAME, "context": ""}


class Model:
    # Single deterministic run (do_sample=False): no seed dependence, so
    # SEEDS has exactly one entry.
    SEEDS = [None]

    SYSTEM_NAME = "qwen2.5-1.5b-CU5B-response-to-treatment"
    SYSTEM_DESCRIPTION = "Fine-tuned Qwen2.5-1.5B, JSON-formatted class + justification generation"

    def __init__(self):
        self.model_name_or_path = os.environ["MODEL_NAME_OR_PATH"]
        self.model_git_ref = os.environ["MODEL_GIT_REF"]

        print(f"Loading model: {self.model_name_or_path}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        )
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully")

    def set_seed(self, seed):
        """Called before each predict call, once per entry in SEEDS. Generation is
        fully deterministic (do_sample=False), so there is nothing to seed."""
        pass

    def generate_response(self, text):
        messages = build_messages(text)
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        # apply_chat_template returns a plain tensor on some transformers versions and a
        # BatchEncoding on others.
        input_ids = (encoded["input_ids"] if hasattr(encoded, "keys") else encoded).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated = self.tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
        return parse_response(generated)

    def predict(self, document_names, texts):
        """
        Generates predictions for one run. Called once per seed by the evaluation
        platform, which handles all file I/O (loading the input documents, writing
        the output).

        Args:
            document_names: name of each document, parallel to texts. Your
                returned dict's keys must be exactly these names (that is
                how each prediction is matched to its document). Using the
                value for anything else in your own logic is optional.
            texts: the document texts, in the same order as document_names.

        Returns:
            A dict of {document_name: document}, one entry per name in
            document_names, in any order. A document has the format of the
            dataset: {"id", "text", "crf"}.
        """
        print("=" * 80)
        print("PREDICTION STARTED")
        print("=" * 80)
        print(f"\nPredicting over {len(texts)} documents")

        documents = {}
        for document_name, text in zip(document_names, texts):
            parsed = self.generate_response(text)
            context = parsed["context"]
            # The model is asked to quote the justification verbatim. Leave it out when
            # the model paraphrased instead of quoting.
            documents[document_name] = {
                "id": document_name,
                "text": text,
                "crf": {
                    "crf_item": [{
                        "item": "response to treatment",
                        "value": parsed["class_name"],
                        "supporting_text": context if context in text else "",
                    }]
                },
            }

        print("=" * 80)
        print("PREDICTION COMPLETED")
        print("=" * 80)
        print(f"\n  Documents processed: {len(texts)}")

        return documents
