import sys

import pytest

from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args


@pytest.fixture
def chunkpipe_args(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["test_chunkpipe_arguments"])
    args = parse_args()
    args.world_size = 1
    args.num_layers = 2
    args.hidden_size = 32
    args.num_attention_heads = 2
    args.max_position_embeddings = 4096
    args.micro_batch_size = 1
    args.training_phase = "sft"
    args.enable_chunkpipe = True
    args.chunksize = 1024
    args.create_attention_mask_in_dataloader = False
    return args


@pytest.mark.parametrize(
    "seq_length, global_batch_size, expected_offsets, expected_microbatches",
    [
        (2049, 1, [0, 1024, 2048, 3072], 3),
        (512, 1, [0, 1024], 1),
        (2048, 8, [0, 1024, 2048], 8),
    ],
)
def test_sft_chunkpipe_geometry(
    chunkpipe_args, seq_length, global_batch_size, expected_offsets, expected_microbatches
):
    chunkpipe_args.seq_length = seq_length
    chunkpipe_args.global_batch_size = global_batch_size
    validate_args(chunkpipe_args)
    config = core_transformer_config_from_args(chunkpipe_args)

    assert config.chunk_num_per_seq == len(expected_offsets) - 1
    assert config.cu_chunks == expected_offsets
    assert config.chunk_sizes == [1024] * config.chunk_num_per_seq
    assert chunkpipe_args.global_batch_size == expected_microbatches
    assert config.chunkpipe_num_microbatches == expected_microbatches


def test_pretrain_chunkpipe_rejects_partial_chunk(chunkpipe_args):
    chunkpipe_args.training_phase = "pretrain"
    chunkpipe_args.seq_length = 2049
    with pytest.raises(RuntimeError, match="seq_length is not divided by chunksize"):
        validate_args(chunkpipe_args)


def test_sft_chunkpipe_vpp_microbatches_after_batch_growth(chunkpipe_args):
    chunkpipe_args.world_size = 4
    chunkpipe_args.pipeline_model_parallel_size = 2
    chunkpipe_args.num_virtual_stages_per_pipeline_rank = 2
    chunkpipe_args.num_layers = 4
    chunkpipe_args.seq_length = 3073
    chunkpipe_args.global_batch_size = 2
    validate_args(chunkpipe_args)
    config = core_transformer_config_from_args(chunkpipe_args)

    assert chunkpipe_args.data_parallel_size == 2
    assert chunkpipe_args.global_batch_size == 8
    assert config.chunkpipe_num_microbatches == 4
