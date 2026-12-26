#!/usr/bin/env python3
"""Deterministic tiny Llama GGUF v3 fixture + f32 reference logits for M2.

Generates:
  - tests/fixtures/tiny_llama_f32.gguf   (valid GGUF v3, all F32 tensors, ~25 KiB)
  - tests/fixtures/tiny_llama_ref.json   (exact f32 forward-pass reference logits
                                          and layer-0 intermediate checkpoints)

Architecture (small enough to run fast under both native -O2 and vitac run):
  dim = 16, hidden_dim = 32, n_layers = 2, n_heads = 4, n_kv_heads = 2 (GQA 2:1),
  head_dim = 4, vocab_size = 32, context_length = 32, rms_eps = 1e-5,
  rope_freq_base = 10000.0, GGUF standard interleaved RoPE (pairs (2i, 2i+1)).

Usage:
  python3 tests/fixtures/make_tiny_llama.py           # regenerate fixtures
  python3 tests/fixtures/make_tiny_llama.py --check   # verify fixtures match
"""
import argparse
import json
import os
import struct
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF_PATH = os.path.join(HERE, "tiny_llama_f32.gguf")
REF_PATH = os.path.join(HERE, "tiny_llama_ref.json")

SEED = 20261226
CFG = {
    "dim": 16,
    "hidden_dim": 32,
    "n_layers": 2,
    "n_heads": 4,
    "n_kv_heads": 2,
    "head_dim": 4,
    "vocab_size": 32,
    "context_length": 32,
    "rms_eps": 1e-5,
    "rope_freq_base": 10000.0,
    "alignment": 32,
}
PROMPT_TOKENS = [1, 3, 7, 12, 5]
GREEDY_STEPS = 5


def gstr(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key: str, vtype: int, payload: bytes) -> bytes:
    return gstr(key) + struct.pack("<I", vtype) + payload


def karray_str(key: str, values) -> bytes:
    body = struct.pack("<IQ", 8, len(values))
    for v in values:
        body += gstr(v)
    return kv(key, 9, body)


def make_weights():
    rng = np.random.default_rng(SEED)
    d = CFG["dim"]
    hd = CFG["hidden_dim"]
    nh = CFG["n_heads"]
    nkv = CFG["n_kv_heads"]
    head_dim = CFG["head_dim"]
    kv_dim = nkv * head_dim
    vs = CFG["vocab_size"]

    def mat(rows, cols, scale=0.25):
        return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)

    def norm_w(size):
        return (1.0 + rng.standard_normal(size) * 0.1).astype(np.float32)

    w = {
        "token_embd.weight": mat(vs, d, 0.3),
        "output_norm.weight": norm_w(d),
        "output.weight": mat(vs, d, 0.25),
    }
    for l in range(CFG["n_layers"]):
        p = f"blk.{l}."
        w[p + "attn_norm.weight"] = norm_w(d)
        w[p + "attn_q.weight"] = mat(nh * head_dim, d, 0.25)
        w[p + "attn_k.weight"] = mat(kv_dim, d, 0.25)
        w[p + "attn_v.weight"] = mat(kv_dim, d, 0.25)
        w[p + "attn_output.weight"] = mat(d, nh * head_dim, 0.25)
        w[p + "ffn_norm.weight"] = norm_w(d)
        w[p + "ffn_gate.weight"] = mat(hd, d, 0.25)
        w[p + "ffn_up.weight"] = mat(hd, d, 0.25)
        w[p + "ffn_down.weight"] = mat(d, hd, 0.25)
    return w


def build_gguf(weights) -> bytes:
    align = CFG["alignment"]
    tokens = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, CFG["vocab_size"])]
    kvs = [
        kv("general.architecture", 8, gstr("llama")),
        kv("general.name", 8, gstr("souffle-tiny-llama-ref")),
        kv("general.alignment", 4, struct.pack("<I", align)),
        kv("llama.context_length", 4, struct.pack("<I", CFG["context_length"])),
        kv("llama.embedding_length", 4, struct.pack("<I", CFG["dim"])),
        kv("llama.block_count", 4, struct.pack("<I", CFG["n_layers"])),
        kv("llama.feed_forward_length", 4, struct.pack("<I", CFG["hidden_dim"])),
        kv("llama.attention.head_count", 4, struct.pack("<I", CFG["n_heads"])),
        kv("llama.attention.head_count_kv", 4, struct.pack("<I", CFG["n_kv_heads"])),
        kv("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", CFG["rms_eps"])),
        kv("llama.rope.freq_base", 6, struct.pack("<f", CFG["rope_freq_base"])),
        kv("llama.rope.dimension_count", 4, struct.pack("<I", CFG["head_dim"])),
        kv("llama.vocab_size", 4, struct.pack("<I", CFG["vocab_size"])),
        kv("tokenizer.ggml.model", 8, gstr("llama")),
        karray_str("tokenizer.ggml.tokens", tokens),
        kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
    ]

    tensor_infos = []
    payload = bytearray()
    for name, arr in weights.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        offset = len(payload)
        payload.extend(raw)
        pad = (-len(payload)) % align
        if pad:
            payload.extend(b"\x00" * pad)
        # GGUF dims are innermost-first: for row-major (rows, cols), dims = [cols, rows].
        dims = list(reversed(arr.shape))
        info = gstr(name) + struct.pack("<I", len(dims))
        for dim in dims:
            info += struct.pack("<Q", dim)
        info += struct.pack("<IQ", 0, offset)  # ggml_type 0 = F32
        tensor_infos.append(info)

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_infos), len(kvs))
    head += b"".join(kvs) + b"".join(tensor_infos)
    head += b"\x00" * ((-len(head)) % align)
    return head + bytes(payload)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, dtype=np.float32)
    scale = np.float32(1.0) / np.sqrt(np.float32(ms + np.float32(eps)))
    return (x * scale * w).astype(np.float32)


def rope_interleaved(vec: np.ndarray, pos: int, head_dim: int, freq_base: float) -> np.ndarray:
    """GGUF / llama.cpp standard Llama RoPE: rotates adjacent pairs (2i, 2i+1)."""
    out = vec.copy()
    n_heads = vec.shape[0] // head_dim
    for h in range(n_heads):
        base = h * head_dim
        for i in range(0, head_dim, 2):
            freq = np.float32(1.0 / (freq_base ** (i / head_dim)))
            angle = np.float32(pos) * freq
            c = np.float32(np.cos(angle))
            s = np.float32(np.sin(angle))
            x0 = out[base + i]
            x1 = out[base + i + 1]
            out[base + i] = np.float32(x0 * c - x1 * s)
            out[base + i + 1] = np.float32(x0 * s + x1 * c)
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp((x - m).astype(np.float32))
    return (e / np.sum(e, dtype=np.float32)).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return (x / (np.float32(1.0) + np.exp(-x).astype(np.float32))).astype(np.float32)


def forward_step(token: int, pos: int, weights, k_cache, v_cache, record_debug=False):
    nh = CFG["n_heads"]
    nkv = CFG["n_kv_heads"]
    hd = CFG["head_dim"]
    kv_mul = nh // nkv
    eps = CFG["rms_eps"]
    fb = CFG["rope_freq_base"]

    x = weights["token_embd.weight"][token].copy()
    debug = {}

    for l in range(CFG["n_layers"]):
        p = f"blk.{l}."
        xn = rmsnorm(x, weights[p + "attn_norm.weight"], eps)
        q = (weights[p + "attn_q.weight"] @ xn).astype(np.float32)
        k = (weights[p + "attn_k.weight"] @ xn).astype(np.float32)
        v = (weights[p + "attn_v.weight"] @ xn).astype(np.float32)

        q = rope_interleaved(q, pos, hd, fb)
        k = rope_interleaved(k, pos, hd, fb)

        k_cache[l, pos] = k
        v_cache[l, pos] = v

        attn_out = np.zeros(nh * hd, dtype=np.float32)
        inv_sqrt_hd = np.float32(1.0 / np.sqrt(hd))
        for h in range(nh):
            qh = q[h * hd:(h + 1) * hd]
            kvh = h // kv_mul
            scores = np.zeros(pos + 1, dtype=np.float32)
            for t in range(pos + 1):
                kh = k_cache[l, t, kvh * hd:(kvh + 1) * hd]
                scores[t] = np.float32(np.dot(qh, kh)) * inv_sqrt_hd
            probs = softmax(scores)
            acc = np.zeros(hd, dtype=np.float32)
            for t in range(pos + 1):
                vh = v_cache[l, t, kvh * hd:(kvh + 1) * hd]
                acc = (acc + probs[t] * vh).astype(np.float32)
            attn_out[h * hd:(h + 1) * hd] = acc

        proj = (weights[p + "attn_output.weight"] @ attn_out).astype(np.float32)
        x = (x + proj).astype(np.float32)

        xn2 = rmsnorm(x, weights[p + "ffn_norm.weight"], eps)
        gate = (weights[p + "ffn_gate.weight"] @ xn2).astype(np.float32)
        up = (weights[p + "ffn_up.weight"] @ xn2).astype(np.float32)
        ffn_hidden = (silu(gate) * up).astype(np.float32)
        ffn_out = (weights[p + "ffn_down.weight"] @ ffn_hidden).astype(np.float32)
        x = (x + ffn_out).astype(np.float32)

        if record_debug and l == 0:
            debug = {
                "blk0_attn_norm": [float(v) for v in xn],
                "blk0_q_rope": [float(v) for v in q],
                "blk0_k_rope": [float(v) for v in k],
                "blk0_attn_out": [float(v) for v in attn_out],
                "blk0_after_layer": [float(v) for v in x],
            }

    x_final = rmsnorm(x, weights["output_norm.weight"], eps)
    logits = (weights["output.weight"] @ x_final).astype(np.float32)
    return logits, debug


def compute_reference(weights):
    n_layers = CFG["n_layers"]
    ctx = CFG["context_length"]
    kv_dim = CFG["n_kv_heads"] * CFG["head_dim"]
    k_cache = np.zeros((n_layers, ctx, kv_dim), dtype=np.float32)
    v_cache = np.zeros((n_layers, ctx, kv_dim), dtype=np.float32)

    prompt_steps = []
    last_logits = None
    for pos, tok in enumerate(PROMPT_TOKENS):
        logits, dbg = forward_step(tok, pos, weights, k_cache, v_cache, record_debug=(pos == 0 or pos == 1))
        step = {
            "pos": pos,
            "token": tok,
            "argmax": int(np.argmax(logits)),
            "logits": [float(v) for v in logits],
        }
        if dbg:
            step["debug"] = dbg
        prompt_steps.append(step)
        last_logits = logits

    greedy_tokens = []
    next_tok = int(np.argmax(last_logits))
    for i in range(GREEDY_STEPS):
        greedy_tokens.append(next_tok)
        pos = len(PROMPT_TOKENS) + i
        logits, _ = forward_step(next_tok, pos, weights, k_cache, v_cache)
        next_tok = int(np.argmax(logits))

    return {
        "generator": "tests/fixtures/make_tiny_llama.py",
        "seed": SEED,
        "rope_convention": "interleaved (GGUF/llama.cpp pairs (2i, 2i+1))",
        "config": CFG,
        "prompt_tokens": PROMPT_TOKENS,
        "prompt_steps": prompt_steps,
        "greedy_next_tokens": greedy_tokens,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify existing fixtures match generator output")
    args = ap.parse_args()

    weights = make_weights()
    gguf_bytes = build_gguf(weights)
    ref_json = json.dumps(compute_reference(weights), indent=2) + "\n"

    if args.check:
        ok = True
        if not os.path.exists(GGUF_PATH) or open(GGUF_PATH, "rb").read() != gguf_bytes:
            print("FAIL tiny_llama_f32.gguf does not match generator", file=sys.stderr)
            ok = False
        if not os.path.exists(REF_PATH) or open(REF_PATH, "r", encoding="utf-8").read() != ref_json:
            print("FAIL tiny_llama_ref.json does not match generator", file=sys.stderr)
            ok = False
        if ok:
            print("ok   tiny_llama fixtures match generator")
        return 0 if ok else 1

    with open(GGUF_PATH, "wb") as f:
        f.write(gguf_bytes)
    with open(REF_PATH, "w", encoding="utf-8") as f:
        f.write(ref_json)
    print(f"wrote {GGUF_PATH} ({len(gguf_bytes)} bytes)")
    print(f"wrote {REF_PATH} ({len(ref_json)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
