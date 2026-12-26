# souffle

**souffle** is an LLM inference engine (Transformer / GGUF) written in the
[Vita](https://github.com/phosphorus-lab/vita) programming language. It loads
GGUF models, runs Llama-style transformers on the CPU, and serves tokens from a
CLI and an OpenAI-compatible HTTP API.

Status: **M1 in progress**. The GGUF v2/v3 header, metadata and tensor table
can be inspected with `souffle inspect`.

## Requirements

- `vitac` built from Vita commit `9a3e9782dfea3c0b8ae8cf96edaa4770ee7bbfc7`
  (see [`VITA_REF`](VITA_REF)), with Clang and LLVM `opt`
- x86-64 GNU/Linux (file handles and other host services are hosted-only)
- Python 3 for the GGUF CLI tests

## Build

```sh
vitac -O2 src/main.vita -o souffle
./souffle --version
# souffle 0.1.0-dev (vita 9a3e978)
```

Or run it with the interpreter:

```sh
vitac run src/main.vita -- --help
```

## Usage

```sh
souffle --version
souffle --help            # or -h
souffle inspect model.gguf
```

`inspect` prints the GGUF version, tensor and metadata counts, the alignment,
the offset where tensor data starts, every metadata entry, and a tensor table
with type, shape, element count and offset. It exits 1 with an error on
standard error for missing, invalid, truncated or unsupported files, and 2 for
usage errors.

## Test

```sh
tests/run_tests.sh                       # uses /workspace/vita/target/release/vitac
VITAC=/path/to/vitac tests/run_tests.sh
```

The suite runs the `float16` unit tests and the GGUF CLI tests, each as a
native `-O2` binary and under `vitac run`.

## Roadmap

| Milestone | Scope | Status |
| --- | --- | --- |
| M1 | GGUF v2/v3 parser (header, all metadata types, tensor infos, alignment), f16/bf16 decoding, `inspect` CLI | foundation done |
| M2 | Llama forward pass in f32: embedding, RMSNorm, RoPE, GQA attention, SwiGLU, KV cache, greedy decoding | planned |
| M3 | F16/BF16 weights, Q8_0 and Q4_0 dequantization, SentencePiece/BPE tokenizer, sampling (temperature, top-k, top-p, seed) | planned |
| M4 | Interactive CLI and OpenAI-compatible streaming HTTP server, performance work and tokens/s benchmarks | planned |
| M5 | Releases, optional GPU elementwise path, docs and changelog | planned |

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): module layout and Vita constraints
- [VITA_NOTES.md](VITA_NOTES.md): Vita gaps and quirks found while building souffle
