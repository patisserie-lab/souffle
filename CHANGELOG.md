# Changelog

All notable changes to **souffle** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
once releases begin.

## [Unreleased]

### Added

- **M1 foundation** (Vita pinned to `9a3e978` in `VITA_REF`):
  - `souffle` CLI (`src/main.vita`, `src/version.vita`) with `inspect <file.gguf>`,
    `--version`, `--help`/`-h`, and exit codes `0` (ok), `1` (file/format error),
    and `2` (usage error).
  - Chunked GGUF v2/v3 reader (`src/gguf.vita`) supporting the header, all 13
    metadata value types, tensor info tables, `general.alignment` (default 32),
    aligned tensor data offset calculation, and header corruption limits.
  - Exact `f16_bits_to_f32` and `bf16_bits_to_f32` decoders (`src/float16.vita`).
  - Test runner and suites (`tests/run_tests.sh`, `tests/test_float16.vita`,
    `tests/test_gguf.py`) exercising both native `-O2` binaries and `vitac run`,
    plus a `version::vita_ref()` vs `VITA_REF` consistency check.
  - Initial `README.md`, `ARCHITECTURE.md`, and `VITA_NOTES.md` (`VN-001`–`VN-007`).

### Documentation

- Added `CHANGELOG.md` and expanded `README.md` (inspect output example, CLI
  exit codes) and `ARCHITECTURE.md` (pipeline overview, GGUF binary layout,
  public API, float16 decoding, testing modes, and `VN-007` cross-reference).
