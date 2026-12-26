# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

from olive.evaluator.olive_evaluator import OliveEvaluatorConfig


class TestEvaluation:
    def test_metrics_config(self):
        metrics_config = [
            {
                "name": "accuracy",
                "type": "accuracy",
                "sub_types": [
                    {"name": "accuracy_score", "priority": 1, "goal": {"type": "max-degradation", "value": 0.01}},
                    {
                        "name": "auroc",
                        "priority": -1,
                        "goal": {"type": "max-degradation", "value": 0.01},
                    },
                    {"name": "f1_score"},
                    {"name": "precision"},
                    {"name": "recall"},
                    {"name": "perplexity"},
                ],
            },
            {
                "name": "hf_accuracy",
                "type": "accuracy",
                "backend": "huggingface_metrics",
                "sub_types": [
                    {"name": "precision", "priority": -1, "goal": {"type": "max-degradation", "value": 0.01}},
                    {
                        "name": "recall",
                        "priority": -1,
                        "metric_config": {
                            "load_params": {"process_id": 0},
                            "compute_params": {"suffix": True},
                            "result_key": "recall",
                        },
                    },
                ],
            },
            {
                "name": "latency",
                "type": "latency",
                "sub_types": [
                    {"name": "avg", "priority": 2, "goal": {"type": "percent-min-improvement", "value": 20}},
                    {"name": "max"},
                    {"name": "min"},
                ],
            },
            {
                "name": "test",
                "type": "custom",
                "sub_types": [
                    {
                        "name": "test",
                        "priority": 3,
                        "higher_is_better": True,
                        "goal": {"type": "max-degradation", "value": 0.01},
                    },
                    {"name": "test"},
                    {"name": "test"},
                ],
            },
        ]

        metrics = OliveEvaluatorConfig(metrics=metrics_config).metrics
        for metric in metrics:
            assert metric.user_config, "user_config should not be None anytime"
            assert metric.name in ["accuracy", "hf_accuracy", "latency", "test"]


def test_grouped_metric_result_uses_exact_name():
    from olive.evaluator import MetricResult, SubMetricResult, flatten_metric_result

    def latency(value):
        return MetricResult(root={"avg": SubMetricResult(value=value, priority=1, higher_is_better=False)})

    metrics = {"latency": latency(10), "latency_gpu": latency(20), "latency-p95": latency(30)}
    for entries in (metrics, dict(reversed(metrics.items()))):
        result = flatten_metric_result(entries)
        for name, expected in metrics.items():
            assert result.get_all_sub_type_metric_value(name) == {"avg": expected.root["avg"].value}
        assert result.get_all_sub_type_metric_value("lat") == {}
