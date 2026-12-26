# souffle

**souffle** is an LLM inference engine (Transformer / GGUF) written in the
[Vita](https://github.com/phosphorus-lab/vita) programming language. It loads
GGUF models, runs Llama-style transformers on the CPU, and serves tokens from a
CLI and an OpenAI-compatible HTTP API.

Status: **M1 foundation done**. The GGUF v2/v3 header, metadata, and tensor
table can be inspected with `souffle inspect`.

## Requirements

- `vitac` built from Vita commit `9a3e9782dfea3c0b8ae8cf96edaa4770ee7bbfc7`
  (see [`VITA_REF`](VITA_REF)), with Clang and LLVM `opt`
- x86-64 GNU/Linux (hosted file and network APIs are not cross-compilable yet;
  see [`VITA_NOTES.md`](VITA_NOTES.md) VN-005)
- Python 3 for the GGUF end-to-end CLI tests

## Build

```sh
vitac -O2 src/main.vita -o souffle
./souffle --version
# souffle 0.1.0-dev (vita 9a3e978)
```

Or run directly with the interpreter:

```sh
vitac run src/main.vita -- --help
```

## Usage

```sh
souffle --version
souffle --help            # or -h
souffle inspect <file.gguf>
```

### `souffle inspect <file.gguf>`

Reads the GGUF header, metadata key-value pairs, and tensor info table in
64 KiB chunks without loading tensor payloads into memory. Output includes:

- Header summary: file path, GGUF version (`2` or `3`), tensor count, metadata
  entry count, `general.alignment` (default `32`), and the byte offset where
  aligned tensor data starts.
- Every metadata entry with its GGUF type and value. String values are
  double-quoted and escaped; arrays show up to 8 elements followed by the total
  count and element type, e.g. `["a", "b", ...] (20000 string)`.
- Tensor table listing index, ggml type, shape, element count, byte offset
  relative to the tensor data section, and tensor name.

Example output:

```text
file: model.gguf
gguf version: 3
tensors: 2
metadata entries: 2
alignment: 32
tensor data offset: 160

metadata:
  general.architecture (string) = "llama"
  general.alignment (uint32) = 32

tensors:
  index  type     shape                  elements     offset       name
  0  F32  [64, 32]  2048  0  token_embd.weight
  1  F16  [64, 64]  4096  8192  blk.0.attn_q.weight
```

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Missing, unreadable, invalid, truncated, or unsupported GGUF file (message on stderr) |
| `2` | CLI usage error (no command, unknown command, or wrong argument count) |

## Test

```sh
tests/run_tests.sh                       # uses /workspace/vita/target/release/vitac
VITAC=/path/to/vitac tests/run_tests.sh
```

`tests/run_tests.sh` verifies that `version::vita_ref()` matches [`VITA_REF`](VITA_REF),
then runs the `float16` unit tests (`tests/test_float16.vita`, including full
65,536-pattern f16/bf16 round-trips) and the GGUF CLI suite (`tests/test_gguf.py`),
each as both a native `-O2` binary and under `vitac run`.

## Roadmap

| Milestone | Scope | Status |
| --- | --- | --- |
| M1 | GGUF v2/v3 parser (header, all metadata types, tensor infos, alignment), f16/bf16 decoding, `inspect` CLI | foundation done |
| M2 | Llama forward pass in f32: embedding, RMSNorm, RoPE, GQA attention, SwiGLU, KV cache, greedy decoding | next |
| M3 | F16/BF16 weights, Q8_0 and Q4_0 dequantization, SentencePiece/BPE tokenizer, sampling (temperature, top-k, top-p, seed) | planned |
| M4 | Interactive CLI and OpenAI-compatible streaming HTTP server, performance work, and tokens/s benchmarks | planned |
| M5 | Releases, optional GPU elementwise path, docs, and changelog | planned |

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): module layout, data flow, GGUF reader design, and Vita workarounds
- [CHANGELOG.md](CHANGELOG.md): notable changes by milestone and release
- [VITA_NOTES.md](VITA_NOTES.md): Vita gaps and quirks found while building souffle (`VN-001`–`VN-007`)
