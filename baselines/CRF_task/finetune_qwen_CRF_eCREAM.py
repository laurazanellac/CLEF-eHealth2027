"""eCREAM (EN / IT) version of notebooks/finetune_qwen_CRF.ipynb.

Same model, LoRA config and training hyper-parameters as the notebook. What changes is the task:
the model fills a 9-item CRF, i.e. generates {"<item>": "<value>", ...}, instead of one RECIST
class. `supporting_text` is empty everywhere in eCREAM, so there is no justification to predict
or score. One language per run, train on `train`, evaluate on `dev`.

    python finetune_qwen_CRF_eCREAM.py --lang EN \
        --data_dir .../eCREAM-CRF_filling-EN --output_dir OUT
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

parser = argparse.ArgumentParser()
parser.add_argument("--lang", choices=["EN", "IT"], required=True)
parser.add_argument("--data_dir", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--gen_batch_size", type=int, default=16)
parser.add_argument("--limit", type=int, default=None, help="use only the first N notes (smoke test)")
args = parser.parse_args()
assert Path(args.data_dir).name.endswith(f"CRF_filling-{args.lang}"), "data_dir / lang mismatch"
out_dir = Path(args.output_dir)
MAX_NEW_TOKENS = 200
UNKNOWN = "unknown"

# Item -> expected values (value vocabulary is English in both languages, as in the data).
ITEMS = {
    "History of drug allergy": "Y | N",
    "Antihypertensive therapy": "Y | N",
    "Body temperature": "<number> | normothermic | hyperthermic",
    "Heart Rate": "<number> | normocardic",
    "Respiratory Rate": "<number> | eupnoic | tachypnoic",
    "Level of autonomy (mobility)": "walking independently | walking with auxiliary aids | "
                                    "walking with physical assistance | bedridden",
    "Level of consciousness (GCS+AVPU)": "<GCS number> | A | V | P | U",
    "SpO2 in AA": "<number>",
    "Brain CT scan, any abnormality": "Y | N",
}


# --- 1. Data -------------------------------------------------------------------------------
def load_split(split):
    examples = []
    for ex in load_from_disk(args.data_dir)[split]:
        values = {a["item"]: a["value"] for group in ex["crf"].values() for a in group}
        assert set(values) == set(ITEMS), values.keys()
        examples.append({"id": ex["id"], "text": ex["text"], "crf": {item: values[item] for item in ITEMS}})
    return examples[:args.limit]


train_examples, dev_examples = load_split("train"), load_split("dev")
print(f"train notes: {len(train_examples)}, dev notes: {len(dev_examples)}")

# --- 2. Prompt (system message + one invented one-shot example, as in the notebook) ---------
ITEM_LIST = "\n".join(f"- {item}: {values}" for item, values in ITEMS.items())
PROMPTS = {
    "EN": {
        "system": f"""You are a clinical assistant specialised in emergency medicine. Given a clinical note, you must fill in a Case Report Form (CRF).

CRF items and possible values:
{ITEM_LIST}

If the note does not report an item, its value is "{UNKNOWN}".

Answer only with a JSON object having exactly the nine items above as keys and their value (a string) as values.

Do not answer anything other than this JSON.""",
        "one_shot": "Patient alert and cooperative, GCS 15. SpO2 97% on room air, HR 82 bpm, RR 16/min. "
                    "Takes ramipril for hypertension. Denies drug allergies.",
    },
    "IT": {
        "system": f"""Sei un assistente clinico specializzato in medicina d'urgenza. Data una nota clinica, devi compilare una Case Report Form (CRF).

Item della CRF e valori possibili:
{ITEM_LIST}

Se la nota non riporta un item, il suo valore è "{UNKNOWN}".

Rispondi solo con un oggetto JSON che abbia come chiavi esattamente i nove item sopra elencati e come valori il loro valore (una stringa).

Non rispondere nient'altro che questo JSON.""",
        "one_shot": "Paziente vigile e collaborante, GCS 15. SpO2 97% in aa, FC 82 bpm, FR 16/min. "
                    "Assume ramipril per ipertensione. Nega allergie a farmaci.",
    },
}
ONE_SHOT_OUTPUT = json.dumps({
    **{item: UNKNOWN for item in ITEMS},
    "History of drug allergy": "N",
    "Antihypertensive therapy": "Y",
    "Heart Rate": "82",
    "Respiratory Rate": "16",
    "Level of consciousness (GCS+AVPU)": "15",
    "SpO2 in AA": "97",
}, ensure_ascii=False)


def build_messages(text):
    return [
        {"role": "system", "content": PROMPTS[args.lang]["system"]},
        {"role": "user", "content": PROMPTS[args.lang]["one_shot"]},
        {"role": "assistant", "content": ONE_SHOT_OUTPUT},
        {"role": "user", "content": text},
    ]


# --- 3. Tokenize with a prompt-masked label sequence (as in the notebook) -------------------
tokenizer = AutoTokenizer.from_pretrained(args.model)


def chat_ids(messages, add_generation_prompt):
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    return out["input_ids"] if hasattr(out, "keys") else out


def tokenize_example(example):
    messages = build_messages(example["text"])
    prompt_ids = chat_ids(messages, add_generation_prompt=True)
    answer = json.dumps(example["crf"], ensure_ascii=False)
    full_ids = chat_ids(messages + [{"role": "assistant", "content": answer}], add_generation_prompt=False)
    prompt_len = next((i for i, (a, b) in enumerate(zip(prompt_ids, full_ids)) if a != b), len(prompt_ids))
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * prompt_len + full_ids[prompt_len:],
    }


def collate(batch):
    max_len = max(len(ex["input_ids"]) for ex in batch)
    pad_values = {"input_ids": tokenizer.pad_token_id, "attention_mask": 0, "labels": -100}
    return {k: torch.tensor([ex[k] + [v] * (max_len - len(ex[k])) for ex in batch]) for k, v in pad_values.items()}


train_dataset = [tokenize_example(ex) for ex in train_examples]
dev_dataset = [tokenize_example(ex) for ex in dev_examples]
answer_lengths = [sum(l != -100 for l in ex["labels"]) for ex in train_dataset + dev_dataset]
print(f"max tokenized length: {max(len(ex['input_ids']) for ex in train_dataset + dev_dataset)}, "
      f"max answer length: {max(answer_lengths)}")
assert max(answer_lengths) <= MAX_NEW_TOKENS


# --- 4. Metrics ----------------------------------------------------------------------------
def normalise(value):
    """Case-insensitive, and 15 == 15.0 (gold uses both spellings)."""
    try:
        return str(float(value))
    except ValueError:
        return value.strip().lower()


def score(gold, pred):
    """accuracy / macro-F1 as in the notebook, computed per item and averaged over the items, plus
    micro P/R/F1 on filled (non-"unknown") fields, since most fields are "unknown"."""
    per_item, tp, n_pred, n_gold = {}, 0, 0, 0
    for item in ITEMS:
        y_true, y_pred = [g[item] for g in gold], [p[item] for p in pred]
        item_tp = sum(t == p != UNKNOWN for t, p in zip(y_true, y_pred))
        item_pred, item_gold = sum(p != UNKNOWN for p in y_pred), sum(t != UNKNOWN for t in y_true)
        per_item[item] = {
            "accuracy": float(np.mean([t == p for t, p in zip(y_true, y_pred)])),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "filled_tp": item_tp, "filled_pred": item_pred, "filled_gold": item_gold,
            "filled_f1": 2 * item_tp / (item_pred + item_gold) if item_pred + item_gold else 0.0,
        }
        tp, n_pred, n_gold = tp + item_tp, n_pred + item_pred, n_gold + item_gold
    return {
        "accuracy": float(np.mean([m["accuracy"] for m in per_item.values()])),
        "macro_f1": float(np.mean([m["macro_f1"] for m in per_item.values()])),
        "filled_precision": tp / n_pred if n_pred else 0.0,
        "filled_recall": tp / n_gold if n_gold else 0.0,
        "filled_f1": 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0,
        "per_item": per_item,
    }


def evaluate_predictions(preds):
    gold = [ex["crf"] for ex in dev_examples]
    norm = lambda rows: [{k: normalise(v) for k, v in row.items()} for row in rows]
    return {"strict": score(gold, preds), "normalised": score(norm(gold), norm(preds))}


def parse_response(text):
    """Returns (crf, parsed_ok). Missing items / unparseable output -> "unknown"."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        obj = json.loads(match.group(0))
        return {item: str(obj.get(item, UNKNOWN)) for item in ITEMS}, set(obj) == set(ITEMS)
    except (AttributeError, json.JSONDecodeError):
        return {item: UNKNOWN for item in ITEMS}, False


def generate_all(model):
    """Greedy decoding as in the notebook, but batched (left padding)."""
    prompts = [chat_ids(build_messages(ex["text"]), add_generation_prompt=True) for ex in dev_examples]
    preds, n_bad = [], 0
    for i in range(0, len(prompts), args.gen_batch_size):
        batch = prompts[i:i + args.gen_batch_size]
        max_len = max(map(len, batch))
        input_ids = torch.tensor([[tokenizer.pad_token_id] * (max_len - len(p)) + p for p in batch])
        mask = torch.tensor([[0] * (max_len - len(p)) + [1] * len(p) for p in batch])
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids.to(model.device), attention_mask=mask.to(model.device),
                max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
        for text in tokenizer.batch_decode(out[:, max_len:], skip_special_tokens=True):
            crf, ok = parse_response(text)
            preds.append(crf)
            n_bad += not ok
    return preds, n_bad


# --- 5. Train (LoRA config and hyper-parameters from the notebook) --------------------------
model = get_peft_model(
    AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16),
    LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ),
)
model.print_trainable_parameters()
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-4,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        save_total_limit=args.epochs,
        logging_steps=5,
        bf16=True,
        report_to=[],
    ),
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    data_collator=collate,
    processing_class=tokenizer,
)
trainer.train()

# --- 6. Compare the epoch checkpoints on the full dev set, pick the best by macro-F1 ---------
del trainer, model
torch.cuda.empty_cache()
checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
assert len(checkpoints) == args.epochs, checkpoints
base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")

results, predictions, eval_model = {}, {}, None
for ckpt in checkpoints:
    if eval_model is None:
        eval_model = PeftModel.from_pretrained(base, ckpt, adapter_name=ckpt.name)
    else:
        eval_model.load_adapter(str(ckpt), adapter_name=ckpt.name)
    eval_model.set_adapter(ckpt.name)
    eval_model.eval()
    preds, n_bad = generate_all(eval_model)
    results[ckpt.name] = {"malformed_outputs": n_bad, **evaluate_predictions(preds)}
    predictions[ckpt.name] = preds
    print(ckpt.name, "malformed:", n_bad,
          {k: round(v, 4) for k, v in results[ckpt.name]["strict"].items() if k != "per_item"}, flush=True)

best = max(results, key=lambda name: results[name]["strict"]["macro_f1"])
summary = {
    "lang": args.lang,
    "model": args.model,
    "best_checkpoint": best,
    "last_checkpoint": checkpoints[-1].name,
    "all_unknown_reference": evaluate_predictions([{item: UNKNOWN for item in ITEMS}] * len(dev_examples)),
    "checkpoints": results,
}
(out_dir / "dev_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
(out_dir / "dev_predictions.json").write_text(json.dumps(
    [{"id": ex["id"], "predicted": p, "gold": ex["crf"]} for ex, p in zip(dev_examples, predictions[best])],
    indent=2, ensure_ascii=False,
))
print("best:", best, json.dumps(results[best], indent=2))
