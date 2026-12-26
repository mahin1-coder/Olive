# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Check distributed evaluator contracts on CPU without an MPI installation."""

import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

from olive.evaluator import olive_evaluator as oe


def test_distributed_accuracy_collects_worker_pairs_once(monkeypatch):
    futures = MagicMock()
    monkeypatch.setitem(sys.modules, "mpi4py.futures", futures)
    executor = futures.MPIPoolExecutor.return_value.__enter__.return_value
    executor.map.return_value = iter(
        [
            (oe.OliveModelOutput([0, 1], [[3, 1], [1, 5]]), [0, 0]),
            (oe.OliveModelOutput([1], [[2, 3]]), [1]),
        ]
    )
    model = MagicMock(num_ranks=2)
    metric = MagicMock(sample_log_num=0)
    with patch.object(oe.OliveEvaluator, "compute_accuracy") as compute:
        result = oe.OnnxEvaluator()._evaluate_distributed_accuracy(  # pylint: disable=protected-access
            model, metric, oe.Device.GPU, ["CUDAExecutionProvider"]
        )
    assert result is compute.return_value
    compute.assert_called_once_with(metric, oe.OliveModelOutput([0, 1, 1], [[3, 1], [1, 5], [2, 3]]), [0, 0, 1])


@pytest.fixture(name="worker")
def worker_fixture(monkeypatch):
    mpi = MagicMock()
    mpi.MPI.COMM_WORLD.Get_rank.return_value = 1
    monkeypatch.setitem(sys.modules, "mpi4py", mpi)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    metric = MagicMock(user_config=None)
    monkeypatch.setattr(oe.Metric, "from_json", lambda _: metric)
    model = MagicMock()
    model.io_config = {"output_names": ["y"]}
    session = model.prepare_session.return_value
    session.run.return_value = [[1.0]]
    monkeypatch.setattr(oe, "ONNXModelHandler", lambda *args, **kwargs: model)
    monkeypatch.setattr(oe.OnnxEvaluator, "get_user_config", lambda *_: ([({"x": [1]}, torch.tensor([1]))], None, None))
    monkeypatch.setattr(oe, "format_data", lambda data, _: data)
    monkeypatch.setattr(oe.OnnxEvaluator, "io_bind_enabled", lambda *_: False)
    config = {
        "model_path": "rank1.onnx",
        "local_rank": 1,
        "world_size": 2,
        "inference_settings": {},
        "providers": ["CUDAExecutionProvider"],
        "metric": {},
    }
    return config, model


@pytest.mark.parametrize(("warmup", "repeats"), [(0, 1), (2, 3)])
def test_distributed_latency_counts_every_measured_run(monkeypatch, worker, warmup, repeats):
    config, model = worker
    monkeypatch.setattr(oe, "get_latency_config_from_metric", lambda _: (warmup, repeats, 0))
    times = oe.OnnxEvaluator._evaluate_distributed_latency_worker(config)  # pylint: disable=protected-access
    assert model.prepare_session.return_value.run.call_count == warmup + repeats
    assert len(times) == repeats
    assert all(duration >= 0 for duration in times)


@pytest.mark.parametrize("task", ["accuracy", "latency"])
@pytest.mark.parametrize("settings", [None, {"io_bind": False}])
def test_distributed_workers_accept_optional_settings(monkeypatch, worker, task, settings):
    config, model = worker
    config.update(inference_settings=settings, providers="CUDAExecutionProvider")
    monkeypatch.setattr(oe, "get_latency_config_from_metric", lambda _: (0, 1, 0))
    getattr(oe.OnnxEvaluator, f"_evaluate_distributed_{task}_worker")(config)
    actual = model.prepare_session.call_args.kwargs["inference_settings"]
    assert actual["execution_provider"] == ["CUDAExecutionProvider"]
    assert actual["provider_options"] == [{"device_id": "1"}]
    if settings is not None:
        assert settings == {"io_bind": False}
        assert actual["io_bind"] is False


@pytest.mark.parametrize("task", ["accuracy", "latency"])
@pytest.mark.parametrize("settings", [None, {"execution_provider": ["CPUExecutionProvider"], "provider_options": [{}]}])
def test_distributed_workers_leave_default_providers_to_model(monkeypatch, worker, task, settings):
    config, model = worker
    config.update(inference_settings=settings, providers=None)
    monkeypatch.setattr(oe, "get_latency_config_from_metric", lambda _: (0, 1, 0))
    getattr(oe.OnnxEvaluator, f"_evaluate_distributed_{task}_worker")(config)
    actual = model.prepare_session.call_args.kwargs
    assert actual["inference_settings"] == (settings or {})
    assert actual["rank"] == 1
