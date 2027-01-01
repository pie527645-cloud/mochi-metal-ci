#!/usr/bin/env python3
"""Generate a compact structurally authentic qwen4exp GGUF v3 test fixture.

Pure Python stdlib, deterministic weights, zero external downloads, zero PII.
Matches Qwen4-35B-A3B architecture topology:
  - 4 trunk layers (blk.0..2 GDN recurrent, blk.1 with PLE, blk.3 QSA full attn)
  - 1 native MTP layer (blk.4 QSA + nextn.* with Q5_K routed experts)
  - Trunk routed experts: IQ4_XS gate/up + Q4_K down
  - Non-4K-aligned data_start (data_start % 4096 == 1120) exercising staged MTLIO
  - Matching MWL1 q4_warmlist.bin and int32 q4_mtp_dv64k_freq.bin subset sidecars
"""
from __future__ import annotations

import argparse
import math
import random
import struct
from pathlib import Path

# GGUF types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10

# GGML tensor types
GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ4_XS = 23

# Exact block sizes & byte sizes
GGML_BLOCK = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
    GGML_IQ4_XS: (256, 136),
}


def _f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_str(v)


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def _pack_kv_i32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<Ii", GGUF_TYPE_INT32, v)


def _pack_kv_f32(k: str, v: float) -> bytes:
    return _pack_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def _pack_kv_bool(k: str, v: bool) -> bytes:
    return _pack_str(k) + struct.pack("<IB", GGUF_TYPE_BOOL, 1 if v else 0)


def _pack_kv_arr_u32(k: str, vals: list[int]) -> bytes:
    return _pack_str(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)


def _pack_kv_arr_i32(k: str, vals: list[int]) -> bytes:
    return _pack_str(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)


def _pack_kv_arr_u64(k: str, vals: list[int]) -> bytes:
    return _pack_str(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT64, len(vals)) + struct.pack(f"<{len(vals)}Q", *vals)


def _pack_kv_arr_bool(k: str, vals: list[bool]) -> bytes:
    return _pack_str(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, len(vals)) + bytes(1 if x else 0 for x in vals)


def _pack_kv_arr_str(k: str, vals: list[str]) -> bytes:
    return _pack_str(k) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(vals)) + b"".join(_pack_str(s) for s in vals)


def _make_qblock_bytes(ttype: int, n_elems: int, rng: random.Random, scale: float = 0.015) -> bytes:
    bs, sz = GGML_BLOCK[ttype]
    assert n_elems % bs == 0
    n_blocks = n_elems // bs
    if ttype == GGML_F32:
        return struct.pack(f"<{n_elems}f", *(rng.uniform(-scale, scale) for _ in range(n_elems)))
    if ttype == GGML_F16:
        return struct.pack(f"<{n_elems}e", *(rng.uniform(-scale, scale) for _ in range(n_elems)))

    d_h = struct.pack("<e", scale)
    dmin_h = struct.pack("<e", scale * 0.25)
    out = bytearray(n_blocks * sz)
    for bi in range(n_blocks):
        base = bi * sz
        if ttype == GGML_Q4_K:
            out[base:base + 2] = d_h
            out[base + 2:base + 4] = dmin_h
            for i in range(4, 16):
                out[base + i] = rng.randrange(0, 16)
            for i in range(16, sz):
                out[base + i] = rng.randrange(0, 256)
        elif ttype == GGML_Q5_K:
            out[base:base + 2] = d_h
            out[base + 2:base + 4] = dmin_h
            for i in range(4, 16):
                out[base + i] = rng.randrange(0, 16)
            for i in range(16, sz):
                out[base + i] = rng.randrange(0, 256)
        elif ttype == GGML_Q6_K:
            for i in range(0, 192):
                out[base + i] = rng.randrange(0, 256)
            for i in range(192, 208):
                out[base + i] = rng.randrange(0, 16)
            out[base + 208:base + 210] = d_h
        elif ttype == GGML_IQ4_XS:
            out[base:base + 2] = d_h
            out[base + 2:base + 4] = struct.pack("<H", 0x0110)
            for i in range(4, 8):
                out[base + i] = 0x11
            for i in range(8, sz):
                out[base + i] = rng.randrange(0, 256)
        else:
            raise ValueError(f"Unsupported type {ttype}")
    return bytes(out)


def _tensor_nbytes(ttype: int, dims: tuple[int, ...]) -> int:
    ne = 1
    for d in dims:
        ne *= d
    bs, sz = GGML_BLOCK[ttype]
    assert ne % bs == 0, f"dims {dims} not divisible by block {bs}"
    return (ne // bs) * sz


def _align_up(v: int, align: int = 32) -> int:
    return (v + align - 1) & ~(align - 1)


def _make_norm_f32(n_elems: int, val: float = 1.0) -> bytes:
    return struct.pack(f"<{n_elems}f", *(val for _ in range(n_elems)))


def _build_vocab(n_vocab: int = 256) -> tuple[list[str], list[int], int, int, int, int]:
    tokens: list[str] = []
    ttypes: list[int] = []
    # Reserve single-byte ASCII tokens + simple words + control tokens
    specials = {
        248: "<|endoftext|>",
        249: "<|im_start|>",
        250: "<|im_end|>",
        251: "<think>",
        252: "</think>",
        253: "<|pad|>",
        254: "<|image_pad|>",
        255: "<|end|>",
    }
    words = [
        "the", "and", "is", "of", "to", "in", "a", "for", "that", "it",
        "on", "with", "as", "are", "be", "this", "by", "or", "from", "at",
        "hello", "world", "hi", "yes", "no", "ok", "test", "code", "math", "Mochi",
    ]
    for i in range(n_vocab):
        if i in specials:
            tokens.append(specials[i])
            ttypes.append(3)  # CONTROL
        elif i < 128:
            ch = chr(i)
            tokens.append(ch if 32 <= i <= 126 or i in (9, 10, 13) else f"<0x{i:02X}>")
            ttypes.append(1 if (32 <= i <= 126 or i in (9, 10, 13)) else 6)
        elif i - 128 < len(words):
            tokens.append(" " + words[i - 128])
            ttypes.append(1)
        else:
            tokens.append(f"t{i}")
            ttypes.append(1)
    return tokens, ttypes, 250, 253, 254, 255


def generate(out_dir: Path, seed: int = 20270101) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    n_layer_trunk = 4
    n_layer_nextn = 1
    n_layer_all = n_layer_trunk + n_layer_nextn  # 5: blk.0..3 trunk, blk.4 MTP
    n_embd = 256
    n_vocab = 256
    n_head = 4
    n_head_kv = 2
    head_k = 64
    head_v = 64
    hc = 4
    hc_dim = n_embd * hc  # 1024
    hc_lr = 64
    n_expert = 32
    n_expert_used = 8
    n_ff_exp = 256
    n_ff_shexp = 256
    ssm_d_conv = 4
    ssm_d_state = 32
    ssm_n_group = 4
    ssm_dt_rank = 8
    ssm_d_inner = ssm_d_state * ssm_dt_rank  # 256
    key_dim = ssm_d_state * ssm_n_group  # 128
    value_dim = ssm_d_state * ssm_dt_rank  # 256
    conv_dim = key_dim * 2 + value_dim  # 512
    idx_n_head = 2
    idx_head_sz = 32
    idx_top_k = 16
    ple_dim = 64
    ple_ngram = 3
    ple_hpn = 2
    ple_n_heads = (ple_ngram - 1) * ple_hpn  # 4
    ple_offsets = [0, 31, 68, 109]
    ple_vsizes = [31, 37, 41, 43]
    ple_rows = ple_offsets[-1] + ple_vsizes[-1]  # 152

    recurrent = [True, True, True, False, False]
    compress_ratios = [0, 0, 0, 4, 4]

    tokens, ttypes, eos_id, pad_id, img_id, _ = _build_vocab(n_vocab)

    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_t(name: str, ttype: int, dims: tuple[int, ...], scale: float = 0.015, norm: bool = False) -> None:
        ne = 1
        for d in dims:
            ne *= d
        if norm:
            assert ttype == GGML_F32
            data = _make_norm_f32(ne, 1.0)
        else:
            data = _make_qblock_bytes(ttype, ne, rng, scale=scale)
        assert len(data) == _tensor_nbytes(ttype, dims)
        tensors.append((name, ttype, dims, data))

    # Global tensors
    add_t("token_embd.weight", GGML_Q5_K, (n_embd, n_vocab), scale=0.05)
    add_t("output.weight", GGML_Q6_K, (n_embd, n_vocab), scale=0.05)
    add_t("output_hc_norm.weight", GGML_F32, (n_embd, hc), norm=True)
    add_t("output_hc_down.weight", GGML_F32, (hc_dim, hc_lr), scale=0.02)
    add_t("output_hc_up.weight", GGML_F32, (hc_lr, hc_dim), scale=0.02)
    add_t("per_layer_token_embd.weight", GGML_F32, (ple_dim, ple_rows), scale=0.02)

    for il in range(n_layer_all):
        is_mtp = il >= n_layer_trunk
        add_t(f"blk.{il}.hc_attn_norm.weight", GGML_F32, (n_embd, hc), norm=True)
        add_t(f"blk.{il}.hc_attn_up.weight", GGML_F32, (hc_lr, hc_dim), scale=0.02)
        add_t(f"blk.{il}.hc_attn_down_inject.weight", GGML_F32, (hc_dim, hc_lr + hc), scale=0.02)
        add_t(f"blk.{il}.hc_ffn_norm.weight", GGML_F32, (n_embd, hc), norm=True)
        add_t(f"blk.{il}.hc_ffn_up.weight", GGML_F32, (hc_lr, hc_dim), scale=0.02)
        add_t(f"blk.{il}.hc_ffn_down_inject.weight", GGML_F32, (hc_dim, hc_lr + hc), scale=0.02)

        if recurrent[il]:
            add_t(f"blk.{il}.attn_qkv_gate.weight", GGML_F32, (n_embd, key_dim * 2 + value_dim * 2), scale=0.02)
            add_t(f"blk.{il}.ssm_conv1d.weight", GGML_F32, (ssm_d_conv, conv_dim), scale=0.02)
            add_t(f"blk.{il}.ssm_dt.bias", GGML_F32, (ssm_dt_rank,), scale=0.05)
            add_t(f"blk.{il}.ssm_a", GGML_F32, (ssm_dt_rank,), norm=True)
            add_t(f"blk.{il}.ssm_beta_alpha.weight", GGML_F32, (n_embd, ssm_dt_rank * 2), scale=0.02)
            add_t(f"blk.{il}.ssm_norm.weight", GGML_F32, (ssm_d_state,), norm=True)
            add_t(f"blk.{il}.ssm_out.weight", GGML_F32, (value_dim, n_embd), scale=0.02)
        else:
            add_t(f"blk.{il}.attn_q.weight", GGML_F32, (n_embd, head_k * n_head * 2), scale=0.02)
            add_t(f"blk.{il}.attn_k.weight", GGML_F32, (n_embd, head_k * n_head_kv), scale=0.02)
            add_t(f"blk.{il}.attn_v.weight", GGML_F32, (n_embd, head_v * n_head_kv), scale=0.02)
            add_t(f"blk.{il}.attn_output.weight", GGML_F32, (head_k * n_head, n_embd), scale=0.02)
            add_t(f"blk.{il}.attn_q_norm.weight", GGML_F32, (head_k,), norm=True)
            add_t(f"blk.{il}.attn_k_norm.weight", GGML_F32, (head_k,), norm=True)
            add_t(f"blk.{il}.indexer.q_proj.weight", GGML_F32, (n_embd, idx_n_head * idx_head_sz), scale=0.02)
            add_t(f"blk.{il}.indexer.k_proj.weight", GGML_F32, (n_embd, idx_head_sz), scale=0.02)
            add_t(f"blk.{il}.indexer.q_norm.weight", GGML_F32, (idx_head_sz,), norm=True)
            add_t(f"blk.{il}.indexer.k_norm.weight", GGML_F32, (idx_head_sz,), norm=True)

        if il == 1:
            add_t(f"blk.{il}.ple_key.weight", GGML_F32, (n_embd, hc_dim), scale=0.02)
            add_t(f"blk.{il}.ple_value.weight", GGML_F32, (n_embd, n_embd), scale=0.02)
            add_t(f"blk.{il}.ple_norm_key.weight", GGML_F32, (n_embd, hc), norm=True)
            add_t(f"blk.{il}.ple_norm_query.weight", GGML_F32, (n_embd, hc), norm=True)
            add_t(f"blk.{il}.ple_norm_conv.weight", GGML_F32, (n_embd, hc), norm=True)
            add_t(f"blk.{il}.ple_conv1d.weight", GGML_F16, (4, 1, hc_dim), scale=0.02)

        # Routed experts: trunk IQ4_XS/Q4_K, MTP Q5_K (requantized to Q4_K at load!)
        gu_type = GGML_Q5_K if is_mtp else GGML_IQ4_XS
        dn_type = GGML_Q5_K if is_mtp else GGML_Q4_K
        add_t(f"blk.{il}.ffn_gate_inp.weight", GGML_F32, (n_embd, n_expert), scale=0.05)
        add_t(f"blk.{il}.ffn_gate_exps.weight", gu_type, (n_embd, n_ff_exp, n_expert), scale=0.02)
        add_t(f"blk.{il}.ffn_up_exps.weight", gu_type, (n_embd, n_ff_exp, n_expert), scale=0.02)
        add_t(f"blk.{il}.ffn_down_exps.weight", dn_type, (n_ff_exp, n_embd, n_expert), scale=0.02)
        add_t(f"blk.{il}.ffn_gate_inp_shexp.weight", GGML_F32, (n_embd,), scale=0.05)
        add_t(f"blk.{il}.ffn_gate_shexp.weight", GGML_F32, (n_embd, n_ff_shexp), scale=0.02)
        add_t(f"blk.{il}.ffn_up_shexp.weight", GGML_F32, (n_embd, n_ff_shexp), scale=0.02)
        add_t(f"blk.{il}.ffn_down_shexp.weight", GGML_F32, (n_ff_shexp, n_embd), scale=0.02)

        if is_mtp:
            add_t(f"blk.{il}.nextn.eh_proj.weight", GGML_F32, (2 * n_embd, n_embd), scale=0.02)
            add_t(f"blk.{il}.nextn.enorm.weight", GGML_F32, (n_embd,), norm=True)
            add_t(f"blk.{il}.nextn.hnorm.weight", GGML_F32, (hc_dim,), norm=True)
            add_t(f"blk.{il}.nextn.hc_head_norm.weight", GGML_F32, (n_embd, hc), norm=True)
            add_t(f"blk.{il}.nextn.hc_head_down.weight", GGML_F32, (hc_dim, hc_lr), scale=0.02)
            add_t(f"blk.{il}.nextn.hc_head_up.weight", GGML_F32, (hc_lr, hc_dim), scale=0.02)

    base_kvs = [
        _pack_kv_str("general.architecture", "qwen4exp"),
        _pack_kv_str("general.type", "model"),
        _pack_kv_str("general.name", "Qwen4-35B-A3B"),
        _pack_kv_u32("general.quantization_version", 2),
        _pack_kv_u32("qwen4exp.block_count", n_layer_all),
        _pack_kv_u32("qwen4exp.feed_forward_length", n_ff_exp),
        _pack_kv_u32("qwen4exp.context_length", 4096),
        _pack_kv_u32("qwen4exp.embedding_length", n_embd),
        _pack_kv_u32("qwen4exp.attention.head_count", n_head),
        _pack_kv_u32("qwen4exp.attention.head_count_kv", n_head_kv),
        _pack_kv_arr_i32("qwen4exp.rope.dimension_sections", [11, 11, 10, 0]),
        _pack_kv_f32("qwen4exp.rope.freq_base", 10000000.0),
        _pack_kv_u32("qwen4exp.rope.dimension_count", 64),
        _pack_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
        _pack_kv_u32("qwen4exp.expert_count", n_expert),
        _pack_kv_u32("qwen4exp.expert_used_count", n_expert_used),
        _pack_kv_u32("qwen4exp.attention.key_length", head_k),
        _pack_kv_u32("qwen4exp.attention.value_length", head_v),
        _pack_kv_u32("qwen4exp.expert_feed_forward_length", n_ff_exp),
        _pack_kv_u32("qwen4exp.expert_shared_feed_forward_length", n_ff_shexp),
        _pack_kv_u32("qwen4exp.nextn_predict_layers", n_layer_nextn),
        _pack_kv_u32("qwen4exp.ssm.conv_kernel", ssm_d_conv),
        _pack_kv_u32("qwen4exp.ssm.state_size", ssm_d_state),
        _pack_kv_u32("qwen4exp.ssm.group_count", ssm_n_group),
        _pack_kv_u32("qwen4exp.ssm.time_step_rank", ssm_dt_rank),
        _pack_kv_u32("qwen4exp.ssm.inner_size", ssm_d_inner),
        _pack_kv_arr_bool("qwen4exp.attention.recurrent_layers", recurrent),
        _pack_kv_u32("qwen4exp.full_attention_interval", 4),
        _pack_kv_u32("qwen4exp.hyper_connection.count", hc),
        _pack_kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr),
        _pack_kv_u32("qwen4exp.attention.indexer.head_count", idx_n_head),
        _pack_kv_u32("qwen4exp.attention.indexer.key_length", idx_head_sz),
        _pack_kv_u32("qwen4exp.attention.indexer.top_k", idx_top_k),
        _pack_kv_arr_u32("qwen4exp.attention.compress_ratios", compress_ratios),
        _pack_kv_arr_u32("qwen4exp.ple.layers", [1]),
        _pack_kv_u32("qwen4exp.ple.ngram_size", ple_ngram),
        _pack_kv_u32("qwen4exp.ple.heads_per_ngram", ple_hpn),
        _pack_kv_u32("qwen4exp.ple.conv_kernel", 4),
        _pack_kv_u32("qwen4exp.ple.eos_token_id", eos_id),
        _pack_kv_u32("qwen4exp.ple.image_token_id", img_id),
        _pack_kv_u32("qwen4exp.embedding_length_per_layer_input", ple_dim),
        _pack_kv_arr_u64("qwen4exp.ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071]),
        _pack_kv_arr_u64("qwen4exp.ple.head_offsets", ple_offsets),
        _pack_kv_arr_u64("qwen4exp.ple.head_vocab_sizes", ple_vsizes),
        _pack_kv_str("tokenizer.ggml.model", "gpt2"),
        _pack_kv_str("tokenizer.ggml.pre", "qwen4"),
        _pack_kv_arr_str("tokenizer.ggml.tokens", tokens),
        _pack_kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        _pack_kv_arr_str("tokenizer.ggml.merges", []),
        _pack_kv_u32("tokenizer.ggml.eos_token_id", eos_id),
        _pack_kv_u32("tokenizer.ggml.padding_token_id", pad_id),
        _pack_kv_bool("tokenizer.ggml.add_bos_token", False),
        _pack_kv_bool("tokenizer.ggml.add_eos_token", False),
        _pack_kv_bool("tokenizer.ggml.clean_spaces", False),
    ]

    # Build tensor info block with offsets
    tinfo = bytearray()
    cur_off = 0
    first_exps_rel_off = None
    for name, ttype, dims, data in tensors:
        cur_off = _align_up(cur_off, 32)
        if first_exps_rel_off is None and name == "blk.0.ffn_gate_exps.weight":
            first_exps_rel_off = cur_off
        tinfo.extend(_pack_str(name))
        tinfo.extend(struct.pack("<I", len(dims)))
        for d in dims:
            tinfo.extend(struct.pack("<Q", d))
        tinfo.extend(struct.pack("<IQ", ttype, cur_off))
        cur_off += len(data)

    # Add dummy string KV to force blk.0.ffn_gate_exps.weight absolute offset % 4096 == 1120!
    assert first_exps_rel_off is not None
    kvs_base = list(base_kvs) + [_pack_kv_str("general.pad_align_test", "")]
    hdr_sz = 24 + sum(len(x) for x in kvs_base) + len(tinfo)
    data_start = _align_up(hdr_sz, 32)
    want_mod = 1120
    cur_mod = (data_start + first_exps_rel_off) % 4096
    pad_len = (want_mod - cur_mod) % 4096
    kvs = list(base_kvs) + [_pack_kv_str("general.pad_align_test", "p" * pad_len)]
    hdr_sz = 24 + sum(len(x) for x in kvs) + len(tinfo)
    data_start = _align_up(hdr_sz, 32)
    actual_mod = (data_start + first_exps_rel_off) % 4096
    assert actual_mod == want_mod, f"Alignment mismatch: {actual_mod} != {want_mod}"

    gguf_path = out_dir / "Qwen4-35B-A3B-TestFixture-UD-IQ4_XS.gguf"
    with gguf_path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for kv in kvs:
            f.write(kv)
        f.write(tinfo)
        pad_hdr = data_start - f.tell()
        assert pad_hdr >= 0
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        written = 0
        for name, _, _, data in tensors:
            nxt = _align_up(written, 32)
            if nxt > written:
                f.write(b"\x00" * (nxt - written))
                written = nxt
            if name == "blk.0.ffn_gate_exps.weight":
                assert f.tell() % 4096 == want_mod
            f.write(data)
            written += len(data)

    # Matching MWL1 q4_warmlist.bin (96 entries across blk.0..3: leaves cold tail e=24..31 for MTLIO)
    wl_path = out_dir / "q4_warmlist.bin"
    wl_entries = [(il, e) for e in range(24) for il in range(n_layer_trunk)]
    with wl_path.open("wb") as f:
        f.write(struct.pack("<4sI", b"MWL1", len(wl_entries)))
        for il, e in wl_entries:
            f.write(struct.pack("<BHB", il, e, 0))

    # Matching q4_mtp_dv64k_freq.bin subset (128 tokens incl. specials 248..255)
    dv_path = out_dir / "q4_mtp_dv64k_freq.bin"
    dv_ids = list(range(120)) + list(range(248, 256))
    with dv_path.open("wb") as f:
        f.write(struct.pack(f"<{len(dv_ids)}i", *dv_ids))

    return {
        "gguf": str(gguf_path),
        "gguf_bytes": str(gguf_path.stat().st_size),
        "exps_mod4096": str(actual_mod),
        "warmlist": str(wl_path),
        "warmlist_entries": str(len(wl_entries)),
        "dv": str(dv_path),
        "dv_entries": str(len(dv_ids)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    info = generate(args.out_dir)
    print("FIXTURE_OK", info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
