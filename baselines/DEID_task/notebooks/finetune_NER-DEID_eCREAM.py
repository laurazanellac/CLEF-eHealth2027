"""eCREAM (EN / IT) version of notebooks/finetune_camembert_NER-DEID.ipynb.

Same pipeline and hyper-parameters as the notebook; only the data loading (HF dataset instead
of UIMA-CAS JSON) and the encoder (--model) change. One language per run, train on `train`,
evaluate on `dev`.

    python finetune_NER-DEID_eCREAM.py --lang EN --model roberta-base \
        --data_dir .../eCREAM-de_identification-EN --output_dir OUT
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from seqeval.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

MAX_LENGTH = 512

parser = argparse.ArgumentParser()
parser.add_argument("--lang", choices=["EN", "IT"], required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--data_dir", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--epochs", type=int, default=30)
args = parser.parse_args()
assert Path(args.data_dir).name.endswith(f"de_identification-{args.lang}"), "data_dir / lang mismatch"
out_dir = Path(args.output_dir)

# --- 1. Data -------------------------------------------------------------------------------
raw_datasets = load_from_disk(args.data_dir).map(
    lambda ex: {"entities": sorted(
        ({"begin": s["begin"], "end": s["end"], "label": s["pii_type_category"]} for s in ex["spans"]),
        key=lambda e: e["begin"],
    )},
    remove_columns=["spans"],
    keep_in_memory=True,  # otherwise `map` writes cache files into data_dir
)
print({split: len(ds) for split, ds in raw_datasets.items()})

# --- 2. BIO label set ----------------------------------------------------------------------
categories = sorted({e["label"] for ds in raw_datasets.values() for ex in ds for e in ex["entities"]})
label_list = ["O"] + [f"{prefix}-{cat}" for cat in categories for prefix in ("B", "I")]
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}

# --- 3. Tokenize + align (as in the notebook) ----------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(args.model)


def align_labels(offsets, entities):
    labels = []
    prev_entity = None
    for start, end in offsets:
        if start == end:
            labels.append(-100)
            prev_entity = None
            continue
        match = next((ent for ent in entities if start < ent["end"] and end > ent["begin"]), None)
        if match is None:
            labels.append(label2id["O"])
            prev_entity = None
        else:
            prefix = "I" if match is prev_entity else "B"
            labels.append(label2id[f"{prefix}-{match['label']}"])
            prev_entity = match
    return labels


def tokenize_and_align(examples):
    tokenized = tokenizer(
        examples["text"], truncation=True, max_length=MAX_LENGTH, return_offsets_mapping=True,
    )
    tokenized["labels"] = [
        align_labels(offsets, entities)
        for offsets, entities in zip(tokenized["offset_mapping"], examples["entities"])
    ]
    tokenized.pop("offset_mapping")
    return tokenized


tokenized_datasets = raw_datasets.map(
    tokenize_and_align, batched=True, remove_columns=raw_datasets["train"].column_names,
    keep_in_memory=True,
)

# --- 4. Model, metrics, training -----------------------------------------------------------
model = AutoModelForTokenClassification.from_pretrained(
    args.model, num_labels=len(label_list), id2label=id2label, label2id=label2id,
)


def decode(logits, labels):
    predictions = np.argmax(logits, axis=-1)
    y_pred = [[id2label[p] for p, l in zip(ps, ls) if l != -100] for ps, ls in zip(predictions, labels)]
    y_true = [[id2label[l] for l in ls if l != -100] for ls in labels]
    return y_true, y_pred


def compute_metrics(eval_pred):
    y_true, y_pred = decode(*eval_pred)
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=3,
        logging_steps=20,
        report_to=[],
    ),
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["dev"],
    data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)
trainer.train()

# --- 5. Evaluate on dev --------------------------------------------------------------------
best = trainer.evaluate()  # best epoch by dev F1, like the notebook
eval_logs = [log for log in trainer.state.log_history if "eval_f1" in log]
last_epoch = eval_logs[args.epochs - 1]

pred_out = trainer.predict(tokenized_datasets["dev"])
y_true, y_pred = decode(pred_out.predictions, pred_out.label_ids)


def predict_entities(text):
    """As in the notebook: merge B-/I- tokens into character spans (surrounding whitespace trimmed)."""
    enc = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        pred_ids = trainer.model(**enc.to(trainer.model.device)).logits[0].argmax(-1).tolist()
    entities, current = [], None
    for (start, end), pred_id in zip(offsets, pred_ids):
        if start == end:
            continue
        label = id2label[pred_id]
        if label == "O":
            current = None
            continue
        prefix, _, ent_type = label.partition("-")
        if prefix == "B" or current is None or current["label"] != ent_type:
            current = {"begin": start, "end": end, "label": ent_type}
            entities.append(current)
        else:
            current["end"] = end
    for e in entities:
        span = text[e["begin"]:e["end"]]
        e["begin"] += len(span) - len(span.lstrip())
        e["end"] -= len(span) - len(span.rstrip())
    return entities


def span_scores(tp, n_pred, n_gold):
    p, r = tp / n_pred if n_pred else 0.0, tp / n_gold if n_gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": n_gold}


# Exact character-span match against ALL gold entities, including those the 512-token
# truncation hides from the token-level metric above.
trainer.model.eval()
tp, n_pred, n_gold, predictions = Counter(), Counter(), Counter(), []
for ex in raw_datasets["dev"]:
    pred = predict_entities(ex["text"])
    gold_set = {(e["begin"], e["end"], e["label"]) for e in ex["entities"]}
    pred_set = {(e["begin"], e["end"], e["label"]) for e in pred}
    tp.update(x[2] for x in gold_set & pred_set)
    n_pred.update(x[2] for x in pred_set)
    n_gold.update(x[2] for x in gold_set)
    predictions.append({"id": ex["id"], "predicted": pred, "gold": ex["entities"]})

results = {
    "lang": args.lang,
    "model": args.model,
    "best_epoch_seqeval": best,
    "last_epoch_seqeval": last_epoch,
    "per_epoch_f1": [log["eval_f1"] for log in eval_logs[:args.epochs]],
    "best_epoch_char_span": {
        "micro": span_scores(sum(tp.values()), sum(n_pred.values()), sum(n_gold.values())),
        **{c: span_scores(tp[c], n_pred[c], n_gold[c]) for c in categories},
    },
}
(out_dir / "dev_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
(out_dir / "dev_predictions.json").write_text(json.dumps(predictions, indent=2, ensure_ascii=False))
print(classification_report(y_true, y_pred))
print(json.dumps(results, indent=2, ensure_ascii=False))

trainer.save_model(str(out_dir / "best"))
tokenizer.save_pretrained(str(out_dir / "best"))
