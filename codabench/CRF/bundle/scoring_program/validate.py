import json
import sys
from collections import Counter

from jsonschema import validate, ValidationError

from schemas import get_items, is_valid_value


def print_bar():
    """Display a bar ('----------')"""
    print("-" * 60)


def load_schema():
    """Load JSON schema for validation"""
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "required": ["Evaluation", "Language", "Systems"],
        "properties": {
            "Evaluation": {
                "type": "string",
                "minLength": 1,
                "description": "Name of the evaluation task",
            },
            "Description": {"type": "string", "description": "Description of the evaluation"},
            "Language": {"type": "string", "description": "Language of the evaluated documents"},
            "Systems": {
                "type": "object",
                "minProperties": 1,
                "maxProperties": 1,
                "description": "Must contain exactly one system",
                "patternProperties": {
                    ".*": {
                        "type": "object",
                        "required": ["Name", "Predictions"],
                        "properties": {
                            "Name": {"type": "string", "description": "System name"},
                            "Description": {"type": "string", "description": "System description"},
                            "Predictions": {
                                "type": "array",
                                "minItems": 1,
                                "description": "List of prediction runs",
                                "items": {
                                    "type": "object",
                                    "required": ["Content", "runtime"],
                                    "properties": {
                                        "Description": {
                                            "type": "string",
                                            "description": "Run description",
                                        },
                                        "runtime": {
                                            "type": ["number", "null"],
                                            "description": "Wall-clock time in seconds for this run, measured by the ingestion program. Null for a predictions file, not run on the platform",
                                        },
                                        "Content": {
                                            "type": "object",
                                            "minProperties": 1,
                                            "description": "Map of document name to that document's CRF. Document names must match reference_data/ filenames (without extension).",
                                            "additionalProperties": {
                                                "type": "object",
                                                "description": "Map of group name to its list of items",
                                                "additionalProperties": {
                                                    "type": "array",
                                                    "items": {
                                                        "type": "object",
                                                        "required": ["item", "value"],
                                                        "properties": {
                                                            "item": {"type": "string", "minLength": 1},
                                                            "value": {
                                                                "type": "string",
                                                                "description": "Value of the item, empty if not filled",
                                                            },
                                                            "supporting_text": {
                                                                "type": "string",
                                                                "description": "Passage supporting the value, empty if none",
                                                            },
                                                        },
                                                    },
                                                },
                                            },
                                        }
                                    },
                                },
                            },
                        },
                    }
                },
            },
        },
    }

    return schema


def report_ignored_items(content, label):
    """Warn about the items and values that are not in the CRF of the language.

    They don't block scoring: an unknown item is ignored, and an invalid value can never be
    right."""
    items = set(get_items())
    unknown, invalid, missing = Counter(), Counter(), Counter()
    for crf in content.values():
        entries = [entry for group in crf.values() for entry in group]
        for entry in entries:
            if entry["item"] not in items:
                unknown[entry["item"]] += 1
            elif entry["value"] and not is_valid_value(entry["item"], entry["value"]):
                invalid[(entry["item"], entry["value"])] += 1
        for item in items - {entry["item"] for entry in entries}:
            missing[item] += 1

    for item, count in unknown.most_common(20):
        print(f"WARNING: {label}: '{item}' is not an item of the CRF, ignored ({count} time(s))")
    for (item, value), count in invalid.most_common(20):
        print(
            f"WARNING: {label}: '{value}' is not a valid value of '{item}', "
            f"it can never be right ({count} time(s))"
        )
    for item, count in sorted(missing.items()):
        print(f"WARNING: {label}: '{item}' is missing in {count} document(s), scored as not filled")


def validate_format(prediction_data, language):
    """Validate predictions against schema and perform additional checks"""
    errors = []

    # 1. Schema validation
    try:
        schema = load_schema()
        validate(instance=prediction_data, schema=schema)
    except ValidationError as e:
        errors.append(f"Schema validation error: {e.message}")
        return False, errors
    except Exception as e:
        errors.append(f"Unexpected validation error: {str(e)}")
        return False, errors

    if prediction_data["Language"] != language:
        errors.append(
            f"The predictions are for language '{prediction_data['Language']}' "
            f"but the references are for '{language}'"
        )
        return False, errors

    # 2. Report the items and values that are not in the CRF
    for system_name, system_data in prediction_data["Systems"].items():
        for run_idx, pred_run in enumerate(system_data["Predictions"], start=1):
            report_ignored_items(pred_run["Content"], f"System '{system_name}', Run {run_idx}")

    return True, []


def print_prediction_info(prediction_data):
    """Print information about the predictions"""
    print_bar()
    print("SUBMISSION INFORMATION")
    print_bar()

    print(f"Evaluation: {prediction_data.get('Evaluation', 'N/A')}")

    print(f"Language: {prediction_data.get('Language', 'N/A')}")

    if "Description" in prediction_data:
        print(f"Description: {prediction_data['Description']}")

    for system_name, system_data in prediction_data.get("Systems", {}).items():
        print(f"\nSystem: {system_name}",)
        print(f"  Name: {system_data.get('Name', 'N/A')}")

        if "Description" in system_data:
            print(f"  Description: {system_data['Description']}")

        predictions = system_data.get("Predictions", [])
        print(f"  Number of Runs: {len(predictions)}")

        if predictions:
            pred = predictions[0]
            content = pred.get("Content", {})
            print(f"  Number of documents: {len(content)}")

            if "Description" in pred:
                print(f"    Run Description: {pred['Description']}")
    print_bar()


def validate_predictions(predictions_file, language):
    # Load predictions
    print(f"\n1. Loading predictions from: {predictions_file}")
    try:
        with open(predictions_file, "r", encoding="utf-8") as f:
            prediction_data = json.load(f)
        print("   File loaded successfully")
    except FileNotFoundError:
        print(f"   ERROR: File not found: {predictions_file}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"   ERROR: Invalid JSON: {str(e)}")
        sys.exit(1)
    except Exception as e:
        print(f"   ERROR: {str(e)}")
        sys.exit(1)

    # Validate predictions
    print("\n2. Validating predictions format...")
    is_valid, errors = validate_format(prediction_data, language)

    if not is_valid:
        print("   VALIDATION FAILED")
        print("\n   Errors:")
        for error in errors:
            print(f"     • {error}")
        sys.exit(1)

    print("   Validation passed")

    # Print predictions info
    print("\n3. Submission Details:")
    print_prediction_info(prediction_data)
