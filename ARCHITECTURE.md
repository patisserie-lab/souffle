# souffle architecture

souffle is built and tested with Vita `9a3e978` (see [`VITA_REF`](VITA_REF)).

## Modules

Modules live in `src/` and are imported by file name, for example `#gguf;`.

| Module | Role | Status |
| --- | --- | --- |
| `version.vita` | `number()` (`0.1.0-dev`) and `vita_ref()` (`9a3e978`), the single source of truth for `--version` | done |
| `float16.vita` | `f16_bits_to_f32` and `bf16_bits_to_f32` | done |
| `gguf.vita` | GGUF v2/v3 reader: header, metadata values, tensor infos, alignment and tensor data offset | done |
| `main.vita` | CLI: `--version`, `--help`/`-h`, `inspect <file.gguf>` | done |
| `tensor` | f32 tensors and kernels (dot, matvec, matmul, RMSNorm, RoPE, softmax) | upcoming (M2) |
| `quant` | F16/BF16/Q8_0/Q4_0 block decoding into f32 | upcoming (M3) |
| `model` | Llama-style forward pass and KV cache | upcoming (M2) |
| `tokenizer` | SentencePiece/BPE tokenizer from GGUF metadata | upcoming (M3) |
| `sample` | greedy, temperature, top-k and top-p sampling | upcoming (M3) |
| `cli` | interactive generation commands | upcoming (M4) |
| `server` | OpenAI-compatible HTTP server with streaming | upcoming (M4) |

## GGUF reader

`gguf::read(path)` opens the file with `file::open(path, "read")` and reads it
through a `Reader` that keeps a buffer filled in 64 KiB chunks from the
`file::Handle`. The whole file is never loaded, and tensor payloads are not
read in M1.

Parsed data:

- magic `GGUF`, version (2 or 3), tensor count, metadata KV count
- metadata values of every GGUF type: uint8, int8, uint16, int16, uint32,
  int32, float32, bool, string, array, uint64, int64, float64. Values are kept
  in the recursive enum `gguf::Value`.
- tensor infos: name, dimensions, ggml type, offset
- alignment from `general.alignment` (default 32) and the tensor data offset,
  the end of the tensor infos rounded up to the alignment

Errors are returned as `Result<Gguf, str>` with a message that names the file
or metadata key. Limits reject corrupt headers: strings above 1 GiB, arrays
above 10^9 elements, nested arrays, and tensors with more than 8 dimensions.

Lists of metadata, tensors and array elements grow geometrically, because
growing by one element per push is quadratic.

## Vita 9a3e978 constraints and workarounds

| Constraint | Workaround in souffle |
| --- | --- |
| No `u8`, `i8` or `u16` types (VN-001) | Bytes and small integers are `u64`; signed values are converted with `signed_from_bits` |
| No bitcast, no shifts, no int-to-float conversion (VN-002) | Split sign/exponent/mantissa with `/` and `%`; turn small integers into floats with `f32::parse(str::format("{}", n))`; scale by powers of two from repeated doubling or halving |
| `file::read_bytes` returns the whole file, hex-encoded on the way (VN-003) | Chunked `file::Handle` reads |
| Assigning a different-length array to a struct field with `&field = ...` keeps the old length | Growable lists return a new list struct instead of mutating the field |
| `[value; n]` shares one value across slots | Safe here because pushes overwrite slots; element writes detach |
| GPU kernels are elementwise `f32`/`f64` arithmetic only (VN-004) | CPU first; GPU only as an optional later experiment |
| Cross-compilation rejects `str::format`, file and network APIs (VN-005) | Target x86-64 GNU/Linux for now |
