# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

import pytest
import torch
from datasets import Dataset as HFDataset

from olive.data.component.dataset import BaseDataset, ClassificationDataset, DummyDataset, TransformersDummyDataset


def get_dict_dataset(length=256, max_samples=None):
    label_name = "original_label"
    input_names = ["input_1", "input_2"]
    data = []
    for i in range(length):
        data.append({input_names[0]: [i, i], input_names[1]: [i, i, i], label_name: i})  # noqa: PERF401
    return ClassificationDataset(data, "original_label", max_samples)


def get_dummy_dataset(length=256):
    input_shapes = [[2], [3]]
    input_names = ["input_1", "input_2"]
    return DummyDataset(input_shapes, input_names, max_samples=length)


def get_hf_dataset():
    length = 300
    data = {"input_1": [], "input_2": [], "original_label": []}
    for i in range(length):
        data["input_1"].append([i, i])
        data["input_2"].append([i, i, i])
        data["original_label"].append(i)
    hf_dataset = HFDataset.from_dict(data)
    hf_dataset.set_format(type="torch", output_all_columns=True)
    return ClassificationDataset(hf_dataset, "original_label", max_samples=256)


class TestDataset:
    def test_base_dataset(self):
        # default
        dataset = get_dict_dataset()
        assert len(dataset) == 256
        assert dataset[0] == ({"input_1": [0, 0], "input_2": [0, 0, 0]}, 0)

        # max_samples < length
        dataset = get_dict_dataset(max_samples=200)
        assert len(dataset) == 200

        # max_samples > length
        dataset = get_dict_dataset(max_samples=300)
        assert len(dataset) == 256

    def test_tokenized_dataset(self):
        input_names = ["input_1", "input_2"]
        data = []
        for i in range(256):
            data.append({input_names[0]: [i, i], input_names[1]: [i, i, i]})  # noqa: PERF401
        dataset = BaseDataset(data, label_col=None, max_samples=None)

        assert len(dataset) == 256
        result = dataset[0]
        assert isinstance(result, dict)
        assert result == {"input_1": [0, 0], "input_2": [0, 0, 0]}


def test_classification_dataset_pairs_transformed_features_and_label():
    """A transform can resample a row on every access."""
    from itertools import count

    draws = count()

    def transform(batch):
        samples = [value + next(draws) for value in batch["value"]]
        return {"feature": samples, "target": samples}

    source = HFDataset.from_dict({"value": [7]}).with_transform(transform)
    dataset = ClassificationDataset(source, "target")

    assert dataset[0] == ({"feature": 7}, 7)
    assert dataset[0] == ({"feature": 8}, 8)


@pytest.mark.parametrize("custom_names", [False, True])
def test_transformers_dummy_dataset_shared_kv_pads_named_cache(monkeypatch, custom_names):
    """Custom ONNX input names should get the same shared buffers as the default names."""
    names = {"ort_past_key_name": "past_key_<id>", "ort_past_value_name": "past_value_<id>"} if custom_names else {}
    dataset = TransformersDummyDataset(
        "local", seq_len=1, past_seq_len=2, max_seq_len=5, use_fp16=True, shared_kv=True, **names
    )
    keys = torch.arange(12, dtype=torch.float16).reshape(2, 2, 3)
    past = [(keys, keys + 12), (keys + 24, keys + 36)]
    sample = (torch.tensor([9]), torch.ones(3), torch.tensor([2]), past)
    monkeypatch.setattr(dataset, "get_merged_sample_with_past_kv_inputs", lambda **_: sample)

    inputs, _ = dataset[0]
    for name, original in dataset.flatten_past_kv_inputs(past).items():
        expected = torch.nn.functional.pad(original, (0, 0, 0, 3))
        torch.testing.assert_close(inputs[name], expected, rtol=0, atol=0)
    assert inputs["input_ids"].tolist() == [9]
    assert inputs["attention_mask"].tolist() == [1, 1, 1]
