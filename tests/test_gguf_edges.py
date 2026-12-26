#!/usr/bin/env python3
"""Edge-case tests for GGUF v2/v3 parsing, CLI validation, and M2 fixtures.

Runs every check under both native -O2 and `vitac run`.

    VITAC=/path/to/vitac python3 tests/test_gguf_edges.py
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VITAC = os.environ.get("VITAC", "/workspace/vita/target/release/vitac")
TINY_LLAMA = os.path.join(ROOT, "tests", "fixtures", "tiny_llama_f32.gguf")

failures = 0
checks = 0


def check(name, ok, detail=""):
    global failures, checks
    checks += 1
    if ok:
        print(f"ok   {name}")
    else:
        failures += 1
        print(f"FAIL {name}")
        if detail:
            print("  " + detail.replace("\n", "\n  "))


def gstr(text):
    b = text.encode("utf-8") if isinstance(text, str) else text
    return struct.pack("<Q", len(b)) + b


def kv(key, vtype, payload):
    return gstr(key) + struct.pack("<I", vtype) + payload


def karray(key, elem_type, fmt, values):
    body = struct.pack("<IQ", elem_type, len(values))
    for v in values:
        body += gstr(v) if elem_type == 8 else struct.pack(fmt, v)
    return kv(key, 9, body)


def tensor(name, dims, ggml_type, offset):
    out = gstr(name) + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    return out + struct.pack("<IQ", ggml_type, offset)


def build_raw(version, kvs, tensors, alignment=32, pad=True):
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs))
    head += b"".join(kvs) + b"".join(tensors)
    raw_len = len(head)
    if pad and alignment > 0:
        head += b"\x00" * ((-len(head)) % alignment)
    return raw_len, len(head), head


class Runner:
    def __init__(self, label, argv):
        self.label = label
        self.argv = argv

    def run(self, *args):
        p = subprocess.run(self.argv + list(args), capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout, p.stderr


def write_file(directory, name, data):
    p = os.path.join(directory, name)
    with open(p, "wb") as f:
        f.write(data)
    return p


def main():
    work = tempfile.mkdtemp(prefix="souffle-edge-")
    try:
        src = os.path.join(work, "src")
        shutil.copytree(os.path.join(ROOT, "src"), src)
        native_bin = os.path.join(work, "souffle")
        built = subprocess.run([VITAC, "-O2", os.path.join(src, "main.vita"), "-o", native_bin],
                               capture_output=True, text=True, timeout=180)
        check("native -O2 build of src/main.vita", built.returncode == 0, built.stderr)
        if built.returncode != 0:
            return 1

        runners = [
            Runner("native", [native_bin]),
            Runner("vitac run", [VITAC, "run", os.path.join(src, "main.vita"), "--"]),
        ]

        # 1. Minimal valid GGUF (0 tensors, 0 metadata entries -> 24 bytes header, aligned to 32)
        _, _, minimal_bytes = build_raw(3, [], [], alignment=32)
        minimal_path = write_file(work, "minimal.gguf", minimal_bytes)

        # 2. Exact alignment boundary: 24-byte header + 40-byte KV = 64 bytes -> data_offset must be 64 (not 96)
        # Key "k" (8+1=9) + vtype (4) + str len (8) + 19 chars = 40 bytes -> 24 + 40 = 64 bytes exact!
        exact_kvs = [kv("k", 8, gstr("a" * 19))]
        exact_raw_len, exact_padded_len, exact_bytes = build_raw(3, exact_kvs, [], alignment=32)
        assert exact_raw_len == 64 and exact_padded_len == 64
        exact_path = write_file(work, "exact-align.gguf", exact_bytes)

        # 3. Extreme scalar boundaries, floats, empty/control/non-UTF-8 strings, empty array, 4D/8D/0-elem/unknown tensors
        edge_kvs = [
            kv("min.i8", 1, struct.pack("<b", -128)),
            kv("max.i8", 1, struct.pack("<b", 127)),
            kv("min.i16", 3, struct.pack("<h", -32768)),
            kv("max.i16", 3, struct.pack("<h", 32767)),
            kv("min.i32", 5, struct.pack("<i", -2147483648)),
            kv("max.i32", 5, struct.pack("<i", 2147483647)),
            kv("min.i64", 11, struct.pack("<q", -(2**63))),
            kv("max.i64", 11, struct.pack("<q", 2**63 - 1)),
            kv("zero.u64", 10, struct.pack("<Q", 0)),
            kv("f32.pinf", 6, struct.pack("<I", 0x7F800000)),
            kv("f32.ninf", 6, struct.pack("<I", 0xFF800000)),
            kv("f32.nan", 6, struct.pack("<I", 0x7FC00000)),
            kv("f32.submin", 6, struct.pack("<I", 0x00000001)),
            kv("f32.maxnorm", 6, struct.pack("<I", 0x7F7FFFFF)),
            kv("f64.pinf", 12, struct.pack("<Q", 0x7FF0000000000000)),
            kv("f64.ninf", 12, struct.pack("<Q", 0xFFF0000000000000)),
            kv("f64.nan", 12, struct.pack("<Q", 0x7FF8000000000000)),
            kv("f64.submin", 12, struct.pack("<Q", 0x0000000000000001)),
            kv("str.empty", 8, gstr("")),
            kv("str.ctrl", 8, gstr("a\nb\tc\rd\\e\"f")),
            kv("str.nonutf8", 8, gstr(b"\xff\xfe\x80")),
            karray("arr.empty", 4, "<I", []),
        ]
        edge_tensors = [
            tensor("t4d", [2, 3, 4, 5], 0, 0),
            tensor("t8d", [1, 1, 1, 1, 1, 1, 2, 3], 1, 512),
            tensor("tzero", [0, 4], 0, 1024),
            tensor("tunk", [4], 999, 1056),
        ]
        _, _, edge_bytes = build_raw(3, edge_kvs, edge_tensors, alignment=32)
        edge_path = write_file(work, "edges.gguf", edge_bytes)

        # 4. Corrupt / invalid GGUF files
        v0 = write_file(work, "v0.gguf", b"GGUF" + struct.pack("<IQQ", 0, 0, 0))
        v4 = write_file(work, "v4.gguf", b"GGUF" + struct.pack("<IQQ", 4, 0, 0))
        bad_bool = write_file(work, "bad-bool.gguf",
                              build_raw(3, [kv("b", 7, struct.pack("<B", 2))], [])[2])
        bad_vtype = write_file(work, "bad-vtype.gguf",
                               build_raw(3, [kv("x", 13, b"\x00" * 8)], [])[2])
        nested_arr = write_file(work, "nested-arr.gguf",
                                build_raw(3, [kv("a", 9, struct.pack("<IQ", 9, 0))], [])[2])
        bad_arr_elem = write_file(work, "bad-arr-elem.gguf",
                                  build_raw(3, [kv("a", 9, struct.pack("<IQ", 13, 0))], [])[2])
        huge_str = write_file(work, "huge-str.gguf",
                              build_raw(3, [kv("s", 8, struct.pack("<Q", 1 << 60))], [])[2])
        huge_arr = write_file(work, "huge-arr.gguf",
                              build_raw(3, [kv("a", 9, struct.pack("<IQ", 4, 1 << 60))], [])[2])
        huge_kv_cnt = write_file(work, "huge-kv.gguf",
                                 b"GGUF" + struct.pack("<IQQ", 3, 0, 1 << 60))
        huge_t_cnt = write_file(work, "huge-t.gguf",
                                b"GGUF" + struct.pack("<IQQ", 3, 1 << 60, 0))
        too_many_dims = write_file(work, "dims9.gguf",
                                   build_raw(3, [], [tensor("bad", [1] * 9, 0, 0)])[2])
        align_zero = write_file(work, "align0.gguf",
                                build_raw(3, [kv("general.alignment", 4, struct.pack("<I", 0))], [], pad=False)[2])
        align_bad = write_file(work, "align12.gguf",
                               build_raw(3, [kv("general.alignment", 4, struct.pack("<I", 12))], [], pad=False)[2])
        align_str = write_file(work, "align-str.gguf",
                               build_raw(3, [kv("general.alignment", 8, gstr("32"))], [])[2])
        trunc_str = write_file(work, "trunc-str.gguf",
                               b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + gstr("k") + struct.pack("<IQ", 8, 20) + b"short")
        trunc_arr = write_file(work, "trunc-arr.gguf",
                               b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + gstr("a") + struct.pack("<IIQ", 9, 4, 5) + struct.pack("<II", 1, 2))

        for r in runners:
            tag = f"[{r.label}]"

            # CLI usage edge cases
            rc, out, err = r.run("--version", "extra")
            check(f"{tag} --version with extra arg exits 2", rc == 2 and out == "", f"rc={rc} out={out!r} err={err!r}")
            rc, out, err = r.run("inspect", minimal_path, minimal_path)
            check(f"{tag} inspect with two files exits 2", rc == 2 and out == "", f"rc={rc} out={out!r} err={err!r}")

            # Minimal GGUF
            rc, out, err = r.run("inspect", minimal_path)
            check(f"{tag} inspect minimal 0-tensor 0-kv GGUF",
                  rc == 0 and "tensors: 0" in out and "metadata entries: 0" in out and "tensor data offset: 32" in out,
                  f"rc={rc}\n{out}\n{err}")

            # Exact alignment boundary
            rc, out, err = r.run("inspect", exact_path)
            check(f"{tag} inspect exact alignment boundary (64 -> 64)",
                  rc == 0 and "tensor data offset: 64" in out,
                  f"rc={rc}\n{out}\n{err}")

            # Valid edge values
            rc, out, err = r.run("inspect", edge_path)
            expected = [
                "min.i8 (int8) = -128",
                "max.i8 (int8) = 127",
                "min.i16 (int16) = -32768",
                "max.i16 (int16) = 32767",
                "min.i32 (int32) = -2147483648",
                "max.i32 (int32) = 2147483647",
                "min.i64 (int64) = -9223372036854775808",
                "max.i64 (int64) = 9223372036854775807",
                "zero.u64 (uint64) = 0",
                "f32.pinf (float32) = inf",
                "f32.ninf (float32) = -inf",
                "f32.nan (float32) = nan",
                "f32.submin (float32) = 1.40129846e-45",
                "f32.maxnorm (float32) = 3.40282347e+38",
                "f64.pinf (float64) = inf",
                "f64.ninf (float64) = -inf",
                "f64.nan (float64) = nan",
                'str.empty (string) = ""',
                'str.ctrl (string) = "a\\nb\\tc\\rd\\\\e\\"f"',
                'str.nonutf8 (string) = "0xfffe80"',
                "arr.empty (array) = [] (0 uint32)",
                "[2, 3, 4, 5]  120  0  t4d",
                "[1, 1, 1, 1, 1, 1, 2, 3]  6  512  t8d",
                "[0, 4]  0  1024  tzero",
                "unknown  [4]  4  1056  tunk",
            ]
            missing = [e for e in expected if e not in out]
            check(f"{tag} inspect extreme scalar/float/string/tensor edges",
                  rc == 0 and not missing,
                  f"rc={rc} missing={missing}\n{out}\n{err}")

            # Tiny Llama M2 fixture inspect
            rc, out, err = r.run("inspect", TINY_LLAMA)
            tiny_expected = [
                "gguf version: 3",
                "tensors: 21",
                "metadata entries: 17",
                'general.architecture (string) = "llama"',
                'general.name (string) = "souffle-tiny-llama-ref"',
                "llama.attention.head_count (uint32) = 4",
                "llama.attention.head_count_kv (uint32) = 2",
                "token_embd.weight",
                "blk.0.attn_q.weight",
                "blk.1.ffn_down.weight",
                "output.weight",
            ]
            tiny_missing = [e for e in tiny_expected if e not in out]
            check(f"{tag} inspect M2 tiny_llama_f32.gguf fixture",
                  rc == 0 and not tiny_missing,
                  f"rc={rc} missing={tiny_missing}\n{out}\n{err}")

            # Negative / corrupt cases
            negatives = [
                ("unsupported version 0", v0, "unsupported GGUF version 0"),
                ("unsupported version 4", v4, "unsupported GGUF version 4"),
                ("invalid bool value 2", bad_bool, "invalid bool value 2"),
                ("unknown value type 13", bad_vtype, "unknown metadata value type 13"),
                ("nested array", nested_arr, "invalid array element type 9"),
                ("invalid array element type 13", bad_arr_elem, "invalid array element type 13"),
                ("unreasonably large string", huge_str, "unreasonably large"),
                ("unreasonably large array", huge_arr, "unreasonably large"),
                ("huge kv_count on truncated file", huge_kv_cnt, "unexpected end of file"),
                ("huge tensor_count on truncated file", huge_t_cnt, "unexpected end of file"),
                ("tensor with 9 dims", too_many_dims, "9 dimensions is more than the supported 8"),
                ("general.alignment=0", align_zero, "invalid general.alignment 0"),
                ("general.alignment=12", align_bad, "invalid general.alignment 12"),
                ("general.alignment string", align_str, "general.alignment must be an unsigned integer"),
                ("truncated string payload", trunc_str, "unexpected end of file"),
                ("truncated array elements", trunc_arr, "unexpected end of file"),
            ]
            for name, target, needle in negatives:
                rc, out, err = r.run("inspect", target)
                check(f"{tag} inspect {name} fails cleanly",
                      rc == 1 and needle in err and out == "",
                      f"rc={rc} out={out!r} err={err!r}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print(f"gguf edge tests: {checks} checks, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
