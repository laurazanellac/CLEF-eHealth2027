import json
import sys

from jsonschema import validate, ValidationError

from schemas import get_role_group, get_valid_labels, get_valid_role_values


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
                                            "description": "Map of document name to that document's list of entities. Document names must match reference_data/ filenames (without extension).",
                                            "patternProperties": {
                                                ".*": {
                                                    "type": "array",
                                                    "description": "List of entities for one document",
                                                    "items": {
                                                        "type": "object",
                                                        "required": ["begin", "end", "pii_type_category", "text"],
                                                        "properties": {
                                                            "begin": {
                                                                "type": "integer",
                                                                "minimum": 0,
                                                                "description": "Character offset start",
                                                            },
                                                            "end": {
                                                                "type": "integer",
                                                                "minimum": 0,
                                                                "description": "Character offset end",
                                                            },
                                                            "pii_type_category": {
                                                                "type": "string",
                                                                "minLength": 1,
                                                                "description": "PII category",
                                                            },
                                                            "pii_type_detail": {
                                                                "type": "string",
                                                                "description": "Detailed type, empty if none",
                                                            },
                                                            "text": {
                                                                "type": "string",
                                                                "description": "Entity text",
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


def validate_entity_offsets(entity, entity_idx):
    """Validate entity offset consistency"""
    errors = []

    begin = entity.get("begin")
    end = entity.get("end")
    text = entity.get("text", "")

    # Check that end > begin
    if end <= begin:
        errors.append(f"Entity {entity_idx}: 'end' ({end}) must be greater than 'begin' ({begin})")

    # Check text length consistency (allowing some tolerance for whitespace)
    expected_length = end - begin
    actual_length = len(text)

    # Allow difference of +/-2 for potential whitespace issues
    if abs(expected_length - actual_length) > 2:
        errors.append(
            f"Entity {entity_idx}: text length ({actual_length}) doesn't match "
            f"offset range ({expected_length}). Text: '{text}'"
        )

    return errors


def validate_label_format(entity, entity_idx, valid_labels=None):
    """Validate entity label format. Returns (structural_errors, schema_errors).

    structural_errors: format issues (empty label, BIO prefix) that should block scoring.
    schema_errors: label not part of the official annotation schema; the entity should be
    dropped from evaluation but this must not block scoring.
    """
    structural_errors = []
    schema_errors = []

    label = entity.get("pii_type_category", "")

    # Check label is not empty
    if not label:
        structural_errors.append(f"Entity {entity_idx}: label is empty")
        return structural_errors, schema_errors

    # Check label doesn't contain BIO prefixes
    if label.startswith("B-") or label.startswith("I-"):
        structural_errors.append(
            f"Entity {entity_idx}: label '{label}' should not contain BIO prefix. "
            f"Use the plain category (e.g., 'DATE' not 'B-DATE')"
        )

    # Check against valid labels if provided
    if valid_labels is not None and label not in valid_labels:
        schema_errors.append(
            f"Entity {entity_idx}: label '{label}' is not part of the official schema and will be ignored. "
            f"Valid labels: {sorted(valid_labels)}"
        )

    return structural_errors, schema_errors


def validate_entity_detail(entity, entity_idx):
    """Validate the detailed type of an entity, when its category has one to evaluate.

    On the other categories the detailed type is not evaluated, so its value is not checked."""
    label = entity.get("pii_type_category", "")
    detail = entity.get("pii_type_detail")
    group = get_role_group(label)
    if not detail or group is None:
        return []

    valid_values = get_valid_role_values()[group]
    if detail not in valid_values:
        return [
            f"Entity {entity_idx}: pii_type_detail '{detail}' is invalid for '{label}'. "
            f"Valid values: {sorted(valid_values)}"
        ]
    return []


def validate_format(prediction_data, language):
    """Validate predictions against schema and perform additional checks"""
    errors = []
    valid_labels = get_valid_labels()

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

    # 2. Check exactly one system
    num_systems = len(prediction_data.get("Systems", {}))
    if num_systems != 1:
        errors.append(f"Expected exactly 1 system, found {num_systems}")
        return False, errors

    # 3. Validate each system
    for system_name, system_data in prediction_data.get("Systems", {}).items():
        predictions = system_data.get("Predictions", [])

        if not predictions:
            errors.append(f"System '{system_name}' has no predictions")
            continue

        # Validate each prediction run
        for run_idx, pred_run in enumerate(predictions):
            content = pred_run.get("Content", {})

            if not isinstance(content, dict):
                errors.append(
                    f"System '{system_name}', Run {run_idx}: "
                    f"Content must be a map of document name to entities, found {type(content)}"
                )
                continue

            # Validate each entity
            for doc_name, doc_entities in content.items():
                if not isinstance(doc_entities, list):
                    errors.append(
                        f"System '{system_name}', Run {run_idx}, Document '{doc_name}': "
                        f"Expected list of entities, found {type(doc_entities)}"
                    )
                    continue

                for entity_idx, entity in enumerate(doc_entities):
                    if not isinstance(entity, dict):
                        errors.append(
                            f"System '{system_name}', Run {run_idx}, Document '{doc_name}', Entity {entity_idx}: "
                            f"Expected dict, found {type(entity)}"
                        )
                        continue

                    # Check required fields
                    required_fields = ["begin", "end", "pii_type_category", "text"]
                    missing_fields = [f for f in required_fields if f not in entity]
                    if missing_fields:
                        errors.append(
                            f"System '{system_name}', Run {run_idx}, Document '{doc_name}', Entity {entity_idx}: "
                            f"Missing required fields: {missing_fields}"
                        )
                        continue

                    # Validate offsets
                    offset_errors = validate_entity_offsets(entity, entity_idx)
                    if offset_errors:
                        for err in offset_errors:
                            errors.append(
                                f"System '{system_name}', Run {run_idx}, Document '{doc_name}': {err}"
                            )

                    # Validate label
                    structural_errors, schema_errors = validate_label_format(
                        entity, entity_idx, valid_labels
                    )
                    if structural_errors:
                        for err in structural_errors:
                            errors.append(
                                f"System '{system_name}', Run {run_idx}, Document '{doc_name}': {err}"
                            )
                    if schema_errors:
                        for err in schema_errors:
                            print(
                                f"WARNING: System '{system_name}', Run {run_idx}, Document '{doc_name}': {err}"
                            )

                    # Validate the detailed type (if any)
                    detail_errors = validate_entity_detail(entity, entity_idx)
                    if detail_errors:
                        for err in detail_errors:
                            errors.append(
                                f"System '{system_name}', Run {run_idx}, Document '{doc_name}': {err}"
                            )

    if errors:
        return False, errors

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
            # Print info about first run
            pred = predictions[0]
            content = pred.get("Content", {})

            total_entities = sum(
                len(doc_entities) for doc_entities in content.values() if isinstance(doc_entities, list)
            )
            num_documents = len(content)

            print(f"  Number of documents: {num_documents}")
            print(f"  Total entities across all documents: {total_entities}")

            if "Description" in pred:
                print(f"    Run Description: {pred['Description']}")

            '''
            # Print some example entities from first document
            if (
                content
                and len(content) > 0
                and isinstance(content[0], list)
                and len(content[0]) > 0
            ):
                print("\n  Sample entities from first document (first 3):")
                for i, entity in enumerate(content[0][:3], 1):
                    print(
                        f"    {i}. [{entity.get('begin')}-{entity.get('end')}] "
                        f'{entity.get("pii_type_category")}: "{entity.get("text")}"'
                    )

            # Print stats per document
            if num_documents > 1:
                print("\n  Entities per document:")
                for doc_idx, doc_entities in enumerate(content):
                    if isinstance(doc_entities, list):
                        print(f"    Document {doc_idx}: {len(doc_entities)} entities")
            '''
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
