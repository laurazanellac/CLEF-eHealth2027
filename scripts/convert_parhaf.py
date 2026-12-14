#!/usr/bin/env python3
"""Download and convert the PARHAF UIMA CAS JSON datasets into plain text + JSON.

Datasets (public, on the Hugging Face Hub):
  - HealthDataHub/PARHAF-pseudo-annotated
  - HealthDataHub/PARHAF-response_to_treatment-annotated

Each CAS JSON file (standalone, with its own type system) is loaded with
dkpro-cassis and written to

    data/<dataset>/<split>/<report>.txt   the document text
    data/<dataset>/<split>/<report>.json  the annotations

where <report> is the source file name without its extension.

Pseudo annotations: a list of
    {"pii_type_detail", "pii_type_summarized", "begin", "end", "text"}
Response to treatment:
    {"oncology": {"response to treatment": <Nomenclature or "not available">}}

Every span is checked: text[begin:end] must equal the span's "text".

Usage:
    python scripts/convert_parhaf.py                  # download + convert both
    python scripts/convert_parhaf.py --input-dir DIR  # convert local copies
        (DIR/<dataset>/... laid out as on the Hub)
"""

import argparse
import json
import sys
from pathlib import Path

from cassis import load_cas_from_json

PSEUDO = "PARHAF-pseudo-annotated"
RESPONSE = "PARHAF-response_to_treatment-annotated"
DATASETS = {PSEUDO: "HealthDataHub/" + PSEUDO, RESPONSE: "HealthDataHub/" + RESPONSE}
SPLITS = ("train", "dev")

ENTITY_TYPE = "webanno.custom.EntiteAnonymisation"
METADATA_TYPE = "webanno.custom.DocumentMetadata"
ROLE_FEATURES = ("RolePER", "RoleLOC", "RoleNUM")

SUMMARY = {
    "FIRST_NAME": "NAME",
    "LAST_NAME": "NAME",
    "ADDRESS": "LOCATION",
    "CITY": "LOCATION",
    "COUNTRY": "LOCATION",
    "PHONE_NUMBER": "CONTACT",
    "URL": "CONTACT",
    "FAMILY_STATUS": "PROFILE",
    "PATIENT_SOCIAL_IDENTITY": "PROFILE",
    "PATIENT_NATIONALITY": "PROFILE",
}


def summarize(category):
    if category in SUMMARY:
        return SUMMARY[category]
    if "DATE" in category:
        return "DATE"
    return category


def get_feature(fs, name):
    """Feature value, or None if the type does not declare the feature."""
    try:
        return fs.get(name)
    except Exception:
        return None


def convert_pseudo(cas):
    text = cas.sofa_string
    spans = []
    for ann in sorted(cas.select(ENTITY_TYPE), key=lambda a: (a.begin, a.end)):
        category = get_feature(ann, "Categorie")
        if not category:
            raise ValueError(f"annotation {ann.begin}-{ann.end} has no Categorie")
        roles = [r for r in (get_feature(ann, f) for f in ROLE_FEATURES) if r]
        if len(roles) > 1:
            raise ValueError(f"annotation {ann.begin}-{ann.end} has several roles: {roles}")
        detail = f"{category}_{roles[0].upper()}" if roles else category
        spans.append({
            "pii_type_detail": detail,
            "pii_type_summarized": summarize(category),
            "begin": ann.begin,
            "end": ann.end,
            "text": ann.get_covered_text(),
        })
    for s in spans:
        if text[s["begin"]:s["end"]] != s["text"]:
            raise ValueError(f"span mismatch at {s['begin']}-{s['end']}: {s['text']!r}")
    return spans


def convert_response(cas):
    values = {get_feature(m, "Nomenclature") for m in cas.select(METADATA_TYPE)} - {None, ""}
    if len(values) > 1:
        raise ValueError(f"several Nomenclature values: {sorted(values)}")
    value = values.pop() if values else "not available"
    return {"oncology": {"response to treatment": value}}


def find_split(path):
    parts = {p.lower() for p in path.parts}
    for split in SPLITS:
        if split in parts:
            return split
    return None


def convert_dataset(name, src, out_root):
    converter = convert_pseudo if name == PSEUDO else convert_response
    counts = {}
    seen = set()
    for f in sorted(src.rglob("*.json")):
        split = find_split(f.relative_to(src))
        if split is None:
            continue
        with open(f, "rb") as fh:
            head = fh.read(4096)
        if b"%TYPES" not in head and b"%FEATURE_STRUCTURES" not in head:
            continue  # not a CAS JSON file (e.g. dataset metadata)
        report = f.stem
        key = (split, report)
        if key in seen:
            raise ValueError(f"duplicate report {report} in {name}/{split}")
        seen.add(key)
        with open(f, "rb") as fh:
            cas = load_cas_from_json(fh)
        try:
            ann = converter(cas)
        except ValueError as e:
            raise ValueError(f"{f}: {e}") from None
        out = out_root / name / split
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{report}.txt").write_text(cas.sofa_string, encoding="utf-8")
        with open(out / f"{report}.json", "w", encoding="utf-8") as fh:
            json.dump(ann, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        counts[split] = counts.get(split, 0) + 1
    return counts


def download(repo_id, dest):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=dest))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, help="local copies (DIR/<dataset>/...); skips download")
    p.add_argument("--download-dir", type=Path, default=Path("raw"), help="where to download (default: raw/)")
    p.add_argument("--output-dir", type=Path, default=Path("data"))
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    args = p.parse_args()

    for name in args.datasets:
        if args.input_dir:
            src = args.input_dir / name
        else:
            src = download(DATASETS[name], args.download_dir / name)
        counts = convert_dataset(name, src, args.output_dir)
        if not counts:
            sys.exit(f"{name}: no CAS JSON files found under {src}")
        print(f"{name}: " + ", ".join(f"{s}={n}" for s, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
