import json
import math
import re
from collections.abc import Mapping


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_PREPROCESSING_KEY_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_LABELS = ("FAKE", "REAL")
_TASK_SAMPLE_UNITS = {"IMAGE": "image", "VIDEO": "clip"}


def _is_ratio(value: object) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _traceable_per_class_metrics(
    value: object,
    sample_count: int,
) -> dict[str, dict[str, float | int]] | None:
    if not isinstance(value, Mapping):
        return None

    metrics: dict[str, dict[str, float | int]] = {}
    for label in _LABELS:
        class_metrics = value.get(label)
        if not isinstance(class_metrics, Mapping):
            continue
        support = class_metrics.get("support")
        if type(support) is not int or support < 0:
            return None
        fields = ("precision", "recall", "f1_score")
        if not all(_is_ratio(class_metrics.get(field)) for field in fields):
            return None
        metrics[label] = {
            "precision": float(class_metrics["precision"]),
            "recall": float(class_metrics["recall"]),
            "f1_score": float(class_metrics["f1_score"]),
            "support": support,
        }
    if set(metrics) != set(_LABELS):
        return None
    if sum(values["support"] for values in metrics.values()) != sample_count:
        return None
    return metrics


def _traceable_confusion_matrix(
    value: object,
    sample_count: int,
) -> dict[str, dict[str, int]] | None:
    if not isinstance(value, Mapping):
        return None

    matrix: dict[str, dict[str, int]] = {}
    for actual_label in _LABELS:
        row = value.get(actual_label)
        if not isinstance(row, Mapping):
            return None
        counts = {}
        for predicted_label in _LABELS:
            count = row.get(predicted_label)
            if type(count) is not int or count < 0:
                return None
            counts[predicted_label] = count
        matrix[actual_label] = counts

    if sum(count for row in matrix.values() for count in row.values()) != sample_count:
        return None
    return matrix


def _traceable_preprocessing(value: object) -> dict[str, str | int | float | bool] | None:
    if not isinstance(value, Mapping) or not value or len(value) > 16:
        return None

    configuration: dict[str, str | int | float | bool] = {}
    for key, setting in value.items():
        if not isinstance(key, str) or not _PREPROCESSING_KEY_PATTERN.fullmatch(key):
            return None
        if type(setting) is str:
            if not setting or len(setting) > 128:
                return None
        elif type(setting) is float:
            if not math.isfinite(setting):
                return None
        elif type(setting) not in (int, bool):
            return None
        configuration[key] = setting
    return dict(sorted(configuration.items()))


def _traceable_source_group_evidence(value: object) -> dict[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    manifest_sha256 = value.get("manifest_sha256")
    training_group_count = value.get("training_group_count")
    evaluation_group_count = value.get("evaluation_group_count")
    overlap_count = value.get("overlap_count")
    if (
        not isinstance(manifest_sha256, str)
        or not _SHA256_PATTERN.fullmatch(manifest_sha256)
        or value.get("verification_method") != "group_id_intersection"
        or type(training_group_count) is not int
        or training_group_count < 1
        or type(evaluation_group_count) is not int
        or evaluation_group_count < 1
        or type(overlap_count) is not int
        or overlap_count != 0
    ):
        return None
    return {
        "manifest_sha256": manifest_sha256.lower(),
        "verification_method": "group_id_intersection",
        "training_group_count": training_group_count,
        "evaluation_group_count": evaluation_group_count,
        "overlap_count": overlap_count,
    }


def parse_evaluation_provenance(
    evaluation_source: str | None,
) -> dict[str, object] | None:
    if not isinstance(evaluation_source, str) or not evaluation_source:
        return None
    if len(evaluation_source) > 1024:
        return None
    try:
        metadata = json.loads(evaluation_source)
    except (TypeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("version")) is not int
        or metadata["version"] != 1
    ):
        return None

    evaluation_type = metadata.get("evaluation_type")
    if not isinstance(evaluation_type, str) or evaluation_type not in {
        "validation",
        "independent_test",
    }:
        return None
    task = metadata.get("task")
    if not isinstance(task, str) or task not in _TASK_SAMPLE_UNITS:
        return None
    sample_unit = metadata.get("sample_unit")
    if sample_unit != _TASK_SAMPLE_UNITS[task]:
        return None
    checkpoint_hash = metadata.get("checkpoint_sha256")
    dataset_hash = metadata.get("dataset_sha256")
    sample_count = metadata.get("sample_count")
    source_group_disjoint = metadata.get("source_group_disjoint")
    label_mapping = metadata.get("label_mapping")
    preprocessing = _traceable_preprocessing(metadata.get("preprocessing"))
    source_group_evidence = None
    if metadata.get("source_group_evidence") is not None:
        source_group_evidence = _traceable_source_group_evidence(
            metadata["source_group_evidence"]
        )
        if source_group_evidence is None:
            return None
    if (
        not isinstance(checkpoint_hash, str)
        or not _SHA256_PATTERN.fullmatch(checkpoint_hash)
        or not isinstance(dataset_hash, str)
        or not _SHA256_PATTERN.fullmatch(dataset_hash)
        or type(sample_count) is not int
        or sample_count <= 0
        or type(source_group_disjoint) is not bool
        or preprocessing is None
        or not isinstance(label_mapping, dict)
        or set(label_mapping) != set(_LABELS)
        or not all(type(value) is int for value in label_mapping.values())
        or label_mapping != {"FAKE": 0, "REAL": 1}
    ):
        return None
    if evaluation_type == "independent_test" and (
        not source_group_disjoint or source_group_evidence is None
    ):
        return None

    per_class_metrics = _traceable_per_class_metrics(
        metadata.get("per_class_metrics"),
        sample_count,
    )
    confusion_matrix = _traceable_confusion_matrix(
        metadata.get("confusion_matrix"),
        sample_count,
    )
    if per_class_metrics and confusion_matrix:
        for label in _LABELS:
            if label in per_class_metrics and per_class_metrics[label]["support"] != sum(
                confusion_matrix[label].values()
            ):
                per_class_metrics = None
                break

    return {
        "evaluation_type": evaluation_type,
        "checkpoint_sha256": checkpoint_hash.lower(),
        "dataset_sha256": dataset_hash.lower(),
        "task": task,
        "sample_unit": sample_unit,
        "sample_count": sample_count,
        "source_group_disjoint": source_group_disjoint,
        "source_group_status": (
            "metadata_declares_disjoint_with_evidence"
            if source_group_disjoint and source_group_evidence
            else "metadata_declares_disjoint_without_evidence"
            if source_group_disjoint
            else "not_declared_disjoint"
        ),
        "source_group_evidence": source_group_evidence,
        "label_mapping": {label: label_mapping[label] for label in _LABELS},
        "preprocessing": preprocessing,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": confusion_matrix,
    }


def has_valid_aggregate_metrics(record: Mapping[str, object]) -> bool:
    return all(
        is_valid_metric_value(record.get(field))
        for field in ("accuracy", "precision", "recall", "f1_score")
    )


def is_valid_metric_value(value: object) -> bool:
    return _is_ratio(value)
