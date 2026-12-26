# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Check distributed evaluator contracts on CPU without an MPI installation."""

import sys
from unittest.mock import MagicMock, patch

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
        result = oe.OnnxEvaluator()._evaluate_distributed_accuracy(
            model, metric, oe.Device.GPU, ["CUDAExecutionProvider"]
        )
    assert result is compute.return_value
    compute.assert_called_once_with(metric, oe.OliveModelOutput([0, 1, 1], [[3, 1], [1, 5], [2, 3]]), [0, 0, 1])
