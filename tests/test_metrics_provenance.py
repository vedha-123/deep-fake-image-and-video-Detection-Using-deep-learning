import json
import unittest

from components.metrics_provenance import (
    has_valid_aggregate_metrics,
    parse_evaluation_provenance,
)


def _metadata(**overrides):
    metadata = {
        "version": 1,
        "evaluation_type": "independent_test",
        "checkpoint_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "task": "IMAGE",
        "sample_unit": "image",
        "sample_count": 4,
        "source_group_disjoint": True,
        "label_mapping": {"FAKE": 0, "REAL": 1},
        "preprocessing": {
            "color_space": "RGB",
            "resize": "224x224",
            "normalization": "mobilenet_v2_preprocess_input",
        },
        "source_group_evidence": {
            "manifest_sha256": "c" * 64,
            "verification_method": "group_id_intersection",
            "training_group_count": 2,
            "evaluation_group_count": 2,
            "overlap_count": 0,
        },
        "per_class_metrics": {
            "FAKE": {
                "precision": 0.5,
                "recall": 0.5,
                "f1_score": 0.5,
                "support": 2,
            },
            "REAL": {
                "precision": 1.0,
                "recall": 1.0,
                "f1_score": 1.0,
                "support": 2,
            },
        },
        "confusion_matrix": {
            "FAKE": {"FAKE": 1, "REAL": 1},
            "REAL": {"FAKE": 0, "REAL": 2},
        },
    }
    metadata.update(overrides)
    return json.dumps(metadata)


class MetricsProvenanceTests(unittest.TestCase):
    def test_traceable_independent_test_includes_per_class_and_confusion_counts(self):
        result = parse_evaluation_provenance(_metadata())

        self.assertEqual(result["evaluation_type"], "independent_test")
        self.assertEqual(result["task"], "IMAGE")
        self.assertEqual(result["sample_unit"], "image")
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["label_mapping"], {"FAKE": 0, "REAL": 1})
        self.assertEqual(result["preprocessing"]["color_space"], "RGB")
        self.assertEqual(
            result["source_group_status"],
            "metadata_declares_disjoint_with_evidence",
        )
        self.assertEqual(result["per_class_metrics"]["FAKE"]["support"], 2)
        self.assertEqual(result["confusion_matrix"]["FAKE"]["REAL"], 1)

    def test_plain_or_incomplete_sources_are_not_traceable(self):
        self.assertIsNone(parse_evaluation_provenance(None))
        self.assertIsNone(parse_evaluation_provenance("validation results"))
        self.assertIsNone(parse_evaluation_provenance(_metadata(checkpoint_sha256="bad")))

    def test_independent_test_requires_source_group_separation(self):
        self.assertIsNone(
            parse_evaluation_provenance(
                _metadata(source_group_disjoint=False)
            )
        )

    def test_independent_test_requires_supporting_group_manifest(self):
        self.assertIsNone(
            parse_evaluation_provenance(
                _metadata(source_group_evidence=None)
            )
        )

    def test_validation_is_not_mislabeled_as_independent_test(self):
        result = parse_evaluation_provenance(
            _metadata(
                evaluation_type="validation",
                source_group_disjoint=False,
                source_group_evidence=None,
            )
        )

        self.assertEqual(result["evaluation_type"], "validation")
        self.assertFalse(result["source_group_disjoint"])

    def test_task_preprocessing_and_runtime_label_mapping_are_required(self):
        for overrides in (
            {"task": None},
            {"sample_unit": "clip"},
            {"preprocessing": None},
            {"label_mapping": {"FAKE": 1, "REAL": 0}},
        ):
            with self.subTest(overrides=overrides):
                self.assertIsNone(
                    parse_evaluation_provenance(_metadata(**overrides))
                )

    def test_video_provenance_uses_clip_sample_unit(self):
        result = parse_evaluation_provenance(
            _metadata(task="VIDEO", sample_unit="clip")
        )

        self.assertEqual(result["task"], "VIDEO")
        self.assertEqual(result["sample_unit"], "clip")

    def test_inconsistent_confusion_counts_are_not_displayable(self):
        result = parse_evaluation_provenance(
            _metadata(
                confusion_matrix={
                    "FAKE": {"FAKE": 1, "REAL": 0},
                    "REAL": {"FAKE": 0, "REAL": 2},
                }
            )
        )

        self.assertIsNotNone(result)
        self.assertIsNone(result["confusion_matrix"])

    def test_malformed_optional_metadata_never_raises(self):
        for bad_value in ([], {"FAKE": []}, {"FAKE": {"FAKE": []}}):
            with self.subTest(value=bad_value):
                source = json.dumps(
                    {
                        "version": 1,
                        "evaluation_type": "validation",
                        "checkpoint_sha256": "a" * 64,
                        "dataset_sha256": "b" * 64,
                        "task": "IMAGE",
                        "sample_unit": "image",
                        "sample_count": 4,
                        "source_group_disjoint": False,
                        "label_mapping": {"FAKE": 0, "REAL": 1},
                        "preprocessing": {
                            "color_space": "RGB",
                            "resize": "224x224",
                        },
                        "confusion_matrix": bad_value,
                    }
                )
                self.assertIsNotNone(parse_evaluation_provenance(source))

    def test_per_class_support_must_cover_the_evaluation_sample(self):
        metadata = json.loads(_metadata())
        metadata["per_class_metrics"]["REAL"]["support"] = 1

        result = parse_evaluation_provenance(json.dumps(metadata))

        self.assertIsNotNone(result)
        self.assertIsNone(result["per_class_metrics"])

    def test_aggregate_metrics_must_be_finite_ratios(self):
        valid_record = {
            "accuracy": 0.8,
            "precision": 0.75,
            "recall": 0.9,
            "f1_score": 0.82,
        }
        self.assertTrue(has_valid_aggregate_metrics(valid_record))

        for invalid_value in (None, float("nan"), float("inf"), -0.1, 1.1, True):
            with self.subTest(value=invalid_value):
                invalid_record = {**valid_record, "accuracy": invalid_value}
                self.assertFalse(has_valid_aggregate_metrics(invalid_record))


if __name__ == "__main__":
    unittest.main()
