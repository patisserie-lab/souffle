# VITA_NOTES

Vita gaps and quirks found while building souffle. We do not fix Vita here;
each entry records what was observed so it can be reported or worked around.

- Recorded against Vita commit `9a3e9782dfea3c0b8ae8cf96edaa4770ee7bbfc7`
  (pinned in [`VITA_REF`](VITA_REF)), `vitac 0.0.2`, x86-64 Linux, Clang/LLVM 19.1.7.
- Mode: `vitac run` = interpreter; native = `vitac [-O2] file -o bin`.
- Entries are numbered VN-001, VN-002, ... Never renumber; add new ones at the end.

## Index

| ID | Title | Category |
| --- | --- | --- |
| VN-001 | No `u8`, `i8` or `u16` integer types | missing feature |
| VN-002 | No bitcast, no shift operators, no int-float conversion | missing feature |
| VN-003 | Binary file reads travel as hex | slow / memory |
| VN-004 | GPU kernels support elementwise `f32`/`f64` arithmetic only | missing feature |
| VN-005 | Cross-compilation rejects `strfromf128` | missing feature |
| VN-006 | `vitafmt --check` fails on Vita's own formatter source | quirk |
| VN-007 | Shared assignment of an array field keeps the old length | quirk |

### VN-001: No `u8`, `i8` or `u16` integer types
- Category: missing feature
- Vita commit: `9a3e978`
- Mode: both
- Repro:
  ```vita
  fn main() { $x: u8 = 1; print(x); }
  ```
- Result: `vita: u8.vita:1:22: type `u8` is not implemented`. `LANGUAGE.md`
  lists signed `i32`, `i64`, `i128` and unsigned `usize`, `u32`, `u64`.
- Impact: binary formats such as GGUF store uint8/int8/uint16/int16 fields.
  souffle keeps them as `u64` and converts signed values by hand.

### VN-002: No bitcast, no shift operators, no int-float conversion
- Category: missing feature
- Vita commit: `9a3e978`
- Mode: both
- Repro:
  ```vita
  fn main() {
      $x: f32 = 1.0;
      print(x.to_bits());      // type `f32` has no method `to_bits`
      $b: u64 = 7;
      print(b << 3);           // expected an expression
      print(b ^ 3);            // unexpected character '^'
      $u: u64 = 3;
      print(f32::from(u));     // float conversion requires f16, bf16, f32 or f64
      $f: f32 = 1.5;
      print(i32::from(f));     // `i32::from` expects an integer
  }
  ```
- Only `&` and `|` exist as bitwise operators.
- Workaround: `bytes::cursor::Cursor` and `bytes::endian` decode f32/f64 from
  bytes, but not f16/bf16. souffle splits bit fields with `/` and `%`, converts
  small integers through decimal text (`f32::parse(str::format("{}", n))`), and
  builds powers of two by doubling or halving (`src/float16.vita`).

### VN-003: Binary file reads travel as hex
- Category: slow / memory
- Vita commit: `9a3e978`
- Mode: both
- Detail: `file::read_bytes` and `Handle.read` return binary data hex-encoded
  across the host bridge ("Binary payloads travel as hex so the text bridge
  never receives invalid UTF-8", `runtime/bootstrap/host_services.vita`), and
  `read_bytes` loads the whole file.
- Measured on native `-O2`, 64 MiB file: whole-file `read_bytes` 547 ms, peak
  RSS about 263 MiB (about 4x the file size); parsing every f32 through a
  cursor afterwards took 2.9 s. Reading in 1 MiB handle chunks took 259 ms.
- Workaround: souffle reads GGUF files through `file::open` handles in 64 KiB
  chunks and never loads tensor data in M1.

### VN-004: GPU kernels support elementwise `f32`/`f64` arithmetic only
- Category: missing feature
- Vita commit: `9a3e978`
- Mode: `vitac gpu` / `vitac gpu-run`
- Detail: kernels are one thread per element. Only straight-line `+`, `-`,
  `*`, `/` and negation are allowed. `exp`, `sqrt`, branches, calls and `f16`
  are rejected (`GPU unsupported expression ... FloatMath(Exp)`,
  `GPU unsupported statement: If`, `GPU kernels support only independent
  f32/f64 values, found f16`). There is no reduction, no matmul and no
  language API for device buffers.
- On this machine `gpu-run` reports `GPU driver library libcuda.so.1
  unavailable` (no GPU).

### VN-005: Cross-compilation rejects `strfromf128`
- Category: missing feature
- Vita commit: `9a3e978`
- Mode: build with `--target`
- Repro: `vitac --target=aarch64-unknown-linux-gnu -c main.vita -o main.o` for
  a program that uses `str::format`, `file`, `net` or `process::arg`.
- Result: `vita: portable target `aarch64-unknown-linux-gnu` does not support
  `strfromf128` yet`. Plain computation, `print` and float math cross-compile.
- Impact: cross-compiled souffle releases are not possible yet.

### VN-006: `vitafmt --check` fails on Vita's own formatter source
- Category: quirk
- Vita commit: `9a3e978`
- Repro: build `vitac -O2 selfhost/src/main.vita -o vitafmt`, then
  `vitafmt --check selfhost/src/formatter.vita`.
- Result: `selfhost/src/formatter.vita: formatting required`, exit 1.
- Note: souffle sources are formatted with `vitafmt --write`.

### VN-007: Shared assignment of an array field keeps the old length
- Category: quirk
- Vita commit: `9a3e978`
- Mode: both
- Repro: in a growable list struct, `? list.len == list.items.len() { ...
  &list.items = out; }` where `out` is longer than `list.items`.
- Result: `vita: array length mismatch`. Plain `list.items = out;` on a struct
  parameter does not update the caller's field either (`index out of bounds`
  on the next push).
- Workaround: return a new list struct from the push function.
