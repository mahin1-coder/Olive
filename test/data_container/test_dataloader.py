# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

import pytest

from olive.data.component.dataloader import LLMAugmentedDataLoader
from olive.data.template import huggingface_data_config_template
from olive.passes.olive_pass import create_pass_from_dict
from test.utils import make_local_tiny_llama


@pytest.mark.parametrize(
    "use_gqa",
    [
        True,
        pytest.param(False, marks=pytest.mark.skip(reason="Dynamo export fails for Llama, need fix")),
    ],
)
def test_llm_augmented_dataloader(tmp_path, use_gqa):
    pytorch_model = make_local_tiny_llama(tmp_path)
    if use_gqa:
        from olive.passes.onnx.model_builder import ModelBuilder

        onnx_model = create_pass_from_dict(ModelBuilder, {"precision": "fp32"}, disable_search=True).run(
            pytorch_model, tmp_path / "onnx_model"
        )
    else:
        from olive.passes.onnx.conversion import OnnxConversion

        onnx_model = create_pass_from_dict(OnnxConversion, {"use_dynamo_exporter": True}, disable_search=True).run(
            pytorch_model, tmp_path / "onnx_model"
        )

    data_config = huggingface_data_config_template(
        model_name=pytorch_model.model_name_or_path,
        task="text-generation",
        load_dataset_config={"data_name": "Salesforce/wikitext", "subset": "wikitext-2-raw-v1", "split": "train"},
        pre_process_data_config={"add_special_tokens": False, "max_seq_len": 10, "max_samples": 1},
    )

    augmented_dataloader = LLMAugmentedDataLoader(
        data_config.to_data_container().create_dataloader(),
        model_path=onnx_model.model_path,
        io_config=onnx_model.io_config,
    )

    assert len(augmented_dataloader) == 1

    for idx, (batch, _) in enumerate(augmented_dataloader):
        assert isinstance(batch, dict)
        assert "input_ids" in batch
        assert "attention_mask" in batch
        assert "past_key_values.0.key" in batch
        assert "past_key_values.0.value" in batch
        if not use_gqa:
            assert "position_ids" in batch
            assert batch["past_key_values.0.key"].shape[2] == (1 if idx % 2 == 0 else 10)
        else:
            assert batch["past_key_values.0.key"].shape[2] == 0


@pytest.mark.parametrize("provided_positions", [True, False])
def test_llm_augmented_dataloader_preserves_inputs_when_adding_kv(tmp_path, provided_positions):
    import onnx
    import torch

    model_path = tmp_path / "decoder.onnx"
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "decoder", [], [])), model_path)
    io_config = {
        "input_names": ["input_ids", "attention_mask", "position_ids", "token_type_ids", "past_key_0", "past_value_0"],
        "input_shapes": [["batch", "seq"]] * 4 + [["batch", 2, "past", 3]] * 2,
        "input_types": ["int64"] * 4 + ["float32"] * 2,
    }
    batch = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    if provided_positions:
        batch.update(position_ids=torch.tensor([[8, 9]]), token_type_ids=torch.tensor([[0, 1]]))
    original = {k: v.clone() for k, v in batch.items()}

    inputs, label = next(iter(LLMAugmentedDataLoader([(batch, 7)], model_path, io_config)))

    assert label == 7
    assert inputs["attention_mask"].tolist() == [[0, 1, 1]]
    assert inputs["past_key_0"].shape == (1, 2, 1, 3)
    assert inputs["position_ids"].tolist() == ([[8, 9]] if provided_positions else [[0, 1]])
    if provided_positions:
        torch.testing.assert_close(inputs["token_type_ids"], batch["token_type_ids"])
    torch.testing.assert_close(batch, original)


@pytest.mark.parametrize("provide_past", [False, True])
@pytest.mark.parametrize("provide_total", [False, True])
def test_llm_augmented_dataloader_fills_missing_sequence_lengths(tmp_path, provide_past, provide_total):
    import onnx
    import torch

    model_path = tmp_path / "decoder.onnx"
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "decoder", [], [])), model_path)
    io_config = {
        "input_names": ["input_ids", "past_seq_len", "total_seq_len", "past_key_0", "past_value_0"],
        "input_shapes": [["batch", "seq"], ["batch", 1], [1]] + [["batch", 2, "past", 3]] * 2,
        "input_types": ["int64"] * 3 + ["float32"] * 2,
    }
    batch = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    if provide_past:
        batch["past_seq_len"] = torch.tensor([[7]])
    if provide_total:
        batch["total_seq_len"] = torch.tensor([9])
    original = {k: v.clone() for k, v in batch.items()}

    inputs, _ = next(iter(LLMAugmentedDataLoader([batch], model_path, io_config)))

    assert inputs["past_seq_len"].tolist() == [[7 if provide_past else 1]]
    assert inputs["total_seq_len"].item() == (9 if provide_total else 3)
    torch.testing.assert_close(batch, original)


def test_llm_augmented_dataloader_keeps_requested_mask_with_total_length(tmp_path):
    import onnx
    import torch

    model_path = tmp_path / "decoder.onnx"
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "decoder", [], [])), model_path)
    io_config = {"input_names": ["input_ids", "attention_mask", "total_seq_len"]}
    batch = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    original = {k: v.clone() for k, v in batch.items()}

    inputs, _ = next(iter(LLMAugmentedDataLoader([batch], model_path, io_config)))

    assert inputs["total_seq_len"].item() == 2
    torch.testing.assert_close(inputs["attention_mask"], original["attention_mask"])
    torch.testing.assert_close(batch, original)
