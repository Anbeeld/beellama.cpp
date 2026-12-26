"""Tiny tied Qwen3.5 with one recurrent and one full-attention block."""
import gguf
import numpy as np


def native_fixture(path):
    w = gguf.GGUFWriter(path, "qwen35")
    w.add_context_length(64)
    w.add_embedding_length(256)
    w.add_block_count(2)
    w.add_feed_forward_length(512)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_key_length(128)
    w.add_value_length(128)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(64)
    w.add_rope_dimension_sections([11, 11, 10, 0])
    w.add_layer_norm_rms_eps(1e-6)
    w.add_full_attention_interval(2)
    w.add_ssm_conv_kernel(4)
    w.add_ssm_inner_size(512)
    w.add_ssm_state_size(128)
    w.add_ssm_time_step_rank(4)
    w.add_ssm_group_count(2)
    w.add_tokenizer_model('llama'); w.add_token_list(['<unk>','<s>','</s>']+list('abcdefghijklmnopqrstuvwxyz')+[' ','.','!'])
    w.add_token_scores([0.0]*32); w.add_token_types([2,3,3]+[1]*29)
    w.add_unk_token_id(0); w.add_bos_token_id(1); w.add_eos_token_id(2)
    w.add_add_bos_token(True); w.add_add_eos_token(False); w.add_add_space_prefix(False)

    rng = np.random.default_rng(41721)

    def matrix(name, rows, columns=256):
        data = rng.normal(0, .02, (rows, columns)).astype(np.float32)
        # Round F32 weights to BF16 precision while retaining F32 storage.
        bits = data.view(np.uint32)
        bits[:] = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        w.add_tensor(name + ".weight", data)

    matrix("token_embd", 32)
    w.add_tensor("output_norm.weight", np.ones(256, np.float32))
    for layer in range(2):
        prefix = f"blk.{layer}."
        for norm in ("attn_norm", "post_attention_norm"):
            w.add_tensor(prefix + norm + ".weight", np.ones(256, np.float32))
        matrix(prefix + "ffn_gate", 512)
        matrix(prefix + "ffn_up", 512)
        matrix(prefix + "ffn_down", 256, 512)
    matrix("blk.0.attn_qkv", 1024)
    matrix("blk.0.attn_gate", 512)
    matrix("blk.0.ssm_conv1d", 1024, 4)
    matrix("blk.0.ssm_beta", 4)
    matrix("blk.0.ssm_alpha", 4)
    matrix("blk.0.ssm_out", 256, 512)
    w.add_tensor("blk.0.ssm_dt.bias", np.full(4, -3., np.float32))
    w.add_tensor("blk.0.ssm_a", -np.ones(4, np.float32))
    for name in ("blk.0.ssm_norm", "blk.1.attn_q_norm", "blk.1.attn_k_norm"):
        w.add_tensor(name + ".weight", np.ones(128, np.float32))
    for name, rows in (("q", 512), ("k", 128), ("v", 128), ("output", 256)):
        matrix("blk.1.attn_" + name, rows)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
