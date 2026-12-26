# souffle architecture

souffle is built and tested against Vita `9a3e978` (see [`VITA_REF`](VITA_REF)).

## Modules

Modules live in `src/` and are imported by file name relative to the importing
file (for example, `#gguf;`).

| Module | Role | Status |
| --- | --- | --- |
| `version.vita` | `number()` (`0.1.0-dev`) and `vita_ref()` (`9a3e978`), single source of truth for `--version` | done |
| `float16.vita` | Exact IEEE binary16 (`f16_bits_to_f32`) and bfloat16 (`bf16_bits_to_f32`) decoding to `f32` | done |
| `gguf.vita` | Chunked GGUF v2/v3 reader: header, metadata values, tensor infos, alignment, and tensor data offset | done |
| `main.vita` | CLI entry point: `--version`, `--help`/`-h`, `inspect <file.gguf>` | done |
| `tensor` | `f32` tensors and CPU kernels (dot, matvec, matmul, RMSNorm, RoPE, softmax) | upcoming (M2) |
| `model` | Llama-style transformer forward pass and KV cache | upcoming (M2) |
| `quant` | F16/BF16/Q8_0/Q4_0 block decoding into `f32` | upcoming (M3) |
| `tokenizer` | SentencePiece/BPE tokenizer loaded from GGUF metadata | upcoming (M3) |
| `sample` | Greedy, temperature, top-k, and top-p sampling | upcoming (M3) |
| `cli` | Interactive generation commands | upcoming (M4) |
| `server` | OpenAI-compatible HTTP server with streaming (`net::poll_ready`) | upcoming (M4) |

## Pipeline overview

In M1, `main.vita` parses CLI arguments and passes the model path to
`gguf::read(path)`:

```text
file::open ──► Reader (64 KiB chunks) ──► gguf::read ──► Gguf ──► souffle inspect
```

From M2 through M4, inference will build on the parsed `Gguf` metadata and
tensor offsets:

```text
Gguf (metadata + tensor table)
  ├─► tokenizer (vocab & merges from GGUF metadata)
  └─► quant / tensor (load & decode weight blocks on demand)
        └─► model (Llama forward pass + KV cache) ──► sample ──► cli / server
```

## GGUF reader (`src/gguf.vita`)

### Binary layout (little-endian)

```text
magic "GGUF" (4 B) | version (u32) | tensor_count (u64) | kv_count (u64)
kv_count metadata entries:   key (string) | value_type (u32) | value
tensor_count tensor infos:   name (string) | n_dims (u32) | dims (u64[n_dims])
                             | ggml_type (u32) | offset (u64)
zero padding to general.alignment (default 32 B)
tensor data section (not read in M1)
```

Strings are length-prefixed (`u64` byte length followed by UTF-8 bytes).

### Streaming and memory

`gguf::read(path)` opens the file with `file::open(path, "read")` and reads
through a buffered `Reader` that refills from the `file::Handle` in 64 KiB
chunks (or larger when a single read asks for more). The whole model file is
never loaded into memory, and tensor payloads are not read in M1. The handle is
always closed before `read` returns.

Metadata lists, tensor lists, and array element lists use geometric growth
(`MetaList`, `TensorList`, `ValueList`) to avoid quadratic copying on large
vocabularies.

### Public API

- `gguf::read(path: str) -> Result<Gguf, str>`
- `gguf::Gguf`, `gguf::Meta`, `gguf::TensorInfo`, `gguf::Value` (recursive enum
  covering all 13 GGUF value types: `uint8`, `int8`, `uint16`, `int16`,
  `uint32`, `int32`, `float32`, `bool`, `string`, `array`, `uint64`, `int64`,
  `float64`)
- `gguf::type_name(t: u64) -> str` and `gguf::ggml_type_name(t: u64) -> str`

### Validation and limits

Errors return `Result::Err(str)` naming the file, metadata key, or tensor index.
Corrupt or unsupported headers are rejected early:

- Bad magic or GGUF version other than `2` or `3`
- Strings longer than 1 GiB (`1073741824` bytes)
- Arrays with more than 10^9 elements, or nested arrays
- Tensors with more than 8 dimensions
- `general.alignment` that is not an unsigned integer or not a non-zero
  multiple of 8

## 16-bit float decoding (`src/float16.vita`)

`f16_bits_to_f32` (IEEE binary16) and `bf16_bits_to_f32` (bfloat16) decode
16-bit little-endian bit patterns (`u64` in `0..65536`) into exact `f32` values
without bitcasts or shift operators (VN-002):

- Sign, exponent, and mantissa fields are extracted with `/` and `%`.
- Small non-negative integers (`< 2^24`) are converted to `f32` via
  `f32::parse(str::format("{}", n))`.
- Powers of two (`-149 <= e <= 127`) are built by repeated doubling or halving
  of `1.0`.
- ±0, subnormals (down to `2^-24` for f16 and `2^-133` for bf16, both exact in
  `f32`), normals, ±Inf, and NaN are handled explicitly.

## Testing and build modes

`tests/run_tests.sh` verifies `version::vita_ref()` against [`VITA_REF`](VITA_REF)
and runs every test in two modes: compiled native `-O2` (`vitac -O2`) and
interpreted (`vitac run`). Because Vita resolves `#module;` imports relative to
the importing file, the runner copies `src/*.vita` and `tests/test_float16.vita`
into a temporary working directory before compiling and running them.

## Vita 9a3e978 constraints and workarounds

See [`VITA_NOTES.md`](VITA_NOTES.md) for full repros and measurements.

| Constraint | Workaround in souffle |
| --- | --- |
| No `u8`, `i8`, or `u16` types (VN-001) | Bytes and small integers are `u64`; signed values are converted with `signed_from_bits` |
| No bitcast, no shifts, no int-to-float conversion (VN-002) | Split sign/exponent/mantissa with `/` and `%`; convert small integers via `f32::parse(str::format("{}", n))`; scale by powers of two from repeated doubling or halving |
| `file::read_bytes` loads the whole file and hex-encodes across the host bridge (VN-003) | Chunked `file::Handle` reads (64 KiB) |
| GPU kernels are elementwise `f32`/`f64` arithmetic only (VN-004) | CPU first; GPU only as an optional later experiment |
| Cross-compilation rejects `str::format`, file, and network APIs (VN-005) | Target x86-64 GNU/Linux for now |
| Assigning a different-length array to a struct field with `&field = ...` keeps the old length (VN-007) | Growable lists return a new list struct instead of mutating the field |
| `[value; n]` shares one value across slots | Safe here because pushes overwrite slots and element writes detach |
