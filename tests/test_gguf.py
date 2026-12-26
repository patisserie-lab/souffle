#!/usr/bin/env python3
"""End-to-end tests for `souffle inspect`, `--version` and `--help`.

Generates synthetic GGUF files in a temporary directory and checks the CLI
both as a native -O2 binary and under `vitac run`.

    VITAC=/path/to/vitac python3 tests/test_gguf.py
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VITAC = os.environ.get("VITAC", "/workspace/vita/target/release/vitac")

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


# ---------------------------------------------------------------- GGUF writer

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


def build(version, kvs, tensors, alignment, payload=b""):
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs))
    head += b"".join(kvs) + b"".join(tensors)
    head += b"\0" * ((-len(head)) % alignment)
    return head, head + payload


def synthetic_v3(alignment=32):
    kvs = [
        kv("general.architecture", 8, gstr("llama")),
        kv("general.name", 8, gstr("souffle \"test\" model")),
        kv("test.u8", 0, struct.pack("<B", 200)),
        kv("test.i8", 1, struct.pack("<b", -5)),
        kv("test.u16", 2, struct.pack("<H", 60000)),
        kv("test.i16", 3, struct.pack("<h", -3000)),
        kv("test.u32", 4, struct.pack("<I", 4000000000)),
        kv("test.i32", 5, struct.pack("<i", -70000)),
        kv("test.f32", 6, struct.pack("<f", 0.1)),
        kv("test.bool.true", 7, struct.pack("<B", 1)),
        kv("test.bool.false", 7, struct.pack("<B", 0)),
        kv("test.u64", 10, struct.pack("<Q", 2**64 - 1)),
        kv("test.i64", 11, struct.pack("<q", -(2**40))),
        kv("test.f64", 12, struct.pack("<d", 2.5)),
        karray("tokenizer.ggml.tokens", 8, None, ["<s>", "</s>", "hello", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"]),
        karray("tokenizer.ggml.scores", 6, "<f", [0.0, -1.5, 2.25]),
        karray("test.i32s", 5, "<i", [-1, 0, 7]),
        karray("test.bools", 7, "<B", [1, 0]),
        karray("test.u64s", 10, "<Q", [2**64 - 1, 5]),
        karray("test.long", 4, "<I", list(range(12))),
    ]
    if alignment != 32:
        kvs.append(kv("general.alignment", 4, struct.pack("<I", alignment)))
    tensors = [
        tensor("token_embd.weight", [64, 32], 0, 0),       # F32
        tensor("blk.0.attn_q.weight", [64, 64], 1, 8192),  # F16
        tensor("blk.0.ffn_gate.weight", [64, 128], 30, 16384),  # BF16
        tensor("blk.0.attn_k.weight", [64, 64], 8, 32768),  # Q8_0
        tensor("output.weight", [64, 32], 2, 36864),      # Q4_0
        tensor("scalar", [], 0, 45056),
    ]
    # Payload: F32, F16, BF16, Q8_0 (34 bytes/block), Q4_0 (18 bytes/block).
    payload = struct.pack("<2048f", *([0.5] * 2048))
    payload += struct.pack("<4096e", *([0.25] * 4096))
    payload += b"\0" * (16384 - len(payload))
    payload += b"\x80\x3f" * 8192
    payload += b"\0" * (32768 - len(payload))
    payload += b"\0" * (34 * 128)
    payload += b"\0" * (36864 - len(payload))
    payload += b"\0" * (18 * 64)
    payload += b"\0" * (45056 - len(payload))
    payload += struct.pack("<f", 1.0)
    head, data = build(3, kvs, tensors, alignment, payload)
    return data, len(head), len(kvs), len(tensors)


def synthetic_v2_big():
    """GGUF v2 with > 64 KiB of metadata, crossing several read chunks."""
    kvs = [kv("general.name", 8, gstr("n" * 100000))]
    kvs.append(karray("tokenizer.ggml.tokens", 8, None, [f"tok{i}" for i in range(20000)]))
    kvs.append(kv("general.alignment", 4, struct.pack("<I", 64)))
    tensors = [tensor("w", [4, 4], 1, 0)]
    head, data = build(2, kvs, tensors, 64, b"\0" * 32)
    return data, len(head)


# ---------------------------------------------------------------- runners

class Runner:
    def __init__(self, label, argv_prefix):
        self.label = label
        self.prefix = argv_prefix

    def run(self, *args):
        p = subprocess.run(self.prefix + list(args), capture_output=True, text=True, timeout=600)
        return p.returncode, p.stdout, p.stderr


def main():
    work = tempfile.mkdtemp(prefix="souffle-test-")
    try:
        src = os.path.join(work, "src")
        shutil.copytree(os.path.join(ROOT, "src"), src)
        binary = os.path.join(work, "souffle")
        build_cmd = [VITAC, "-O2", os.path.join(src, "main.vita"), "-o", binary]
        p = subprocess.run(build_cmd, capture_output=True, text=True)
        check("native -O2 build of src/main.vita", p.returncode == 0, p.stderr)
        if p.returncode != 0:
            return 1
        runners = [
            Runner("native", [binary]),
            Runner("vitac run", [VITAC, "run", os.path.join(src, "main.vita"), "--"]),
        ]

        data, data_offset, nkv, ntensors = synthetic_v3()
        path = os.path.join(work, "model.gguf")
        with open(path, "wb") as f:
            f.write(data)
        big, big_offset = synthetic_v2_big()
        big_path = os.path.join(work, "big-v2.gguf")
        with open(big_path, "wb") as f:
            f.write(big)
        aligned, aligned_offset, _, _ = synthetic_v3(alignment=64)
        aligned_path = os.path.join(work, "align64.gguf")
        with open(aligned_path, "wb") as f:
            f.write(aligned)

        bad_magic = os.path.join(work, "bad-magic.gguf")
        with open(bad_magic, "wb") as f:
            f.write(b"GGML" + data[4:])
        truncated = os.path.join(work, "truncated.gguf")
        with open(truncated, "wb") as f:
            f.write(data[: data_offset - 16])  # cut inside the tensor info table
        truncated_header = os.path.join(work, "truncated-header.gguf")
        with open(truncated_header, "wb") as f:
            f.write(data[:10])
        empty = os.path.join(work, "empty.gguf")
        open(empty, "wb").close()
        v1 = os.path.join(work, "v1.gguf")
        with open(v1, "wb") as f:
            f.write(data[:4] + struct.pack("<I", 1) + data[8:])
        missing = os.path.join(work, "missing.gguf")

        ref = open(os.path.join(ROOT, "VITA_REF")).read().strip()

        for r in runners:
            tag = f"[{r.label}]"
            rc, out, err = r.run("--version")
            check(f"{tag} --version", rc == 0 and out == f"souffle 0.1.0-dev (vita {ref[:7]})\n",
                  f"rc={rc} out={out!r} err={err!r}")
            for flag in ("--help", "-h"):
                rc, out, err = r.run(flag)
                check(f"{tag} {flag}", rc == 0 and out.startswith("usage: souffle") and "inspect <file.gguf>" in out,
                      f"rc={rc} out={out!r}")
            rc, out, err = r.run()
            check(f"{tag} no arguments exits 2", rc == 2 and "usage: souffle" in err, f"rc={rc} err={err!r}")
            rc, out, err = r.run("frobnicate")
            check(f"{tag} unknown command exits 2", rc == 2 and "unknown command" in err, f"rc={rc} err={err!r}")
            rc, out, err = r.run("inspect")
            check(f"{tag} inspect without file exits 2", rc == 2, f"rc={rc} err={err!r}")

            rc, out, err = r.run("inspect", path)
            expected = [
                "gguf version: 3",
                f"tensors: {ntensors}",
                f"metadata entries: {nkv}",
                "alignment: 32",
                f"tensor data offset: {data_offset}",
                'general.architecture (string) = "llama"',
                'general.name (string) = "souffle \\"test\\" model"',
                "test.u8 (uint8) = 200",
                "test.i8 (int8) = -5",
                "test.u16 (uint16) = 60000",
                "test.i16 (int16) = -3000",
                "test.u32 (uint32) = 4000000000",
                "test.i32 (int32) = -70000",
                "test.f32 (float32) = 1.00000001e-01",
                "test.bool.true (bool) = true",
                "test.bool.false (bool) = false",
                "test.u64 (uint64) = 18446744073709551615",
                "test.i64 (int64) = -1099511627776",
                "test.f64 (float64) = 2.5000000000000000e+00",
                'tokenizer.ggml.tokens (array) = ["<s>", "</s>", "hello", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"] (4 string)',
                "tokenizer.ggml.scores (array) = [0.00000000e+00, -1.50000000e+00, 2.25000000e+00] (3 float32)",
                "test.i32s (array) = [-1, 0, 7] (3 int32)",
                "test.bools (array) = [true, false] (2 bool)",
                "test.u64s (array) = [18446744073709551615, 5] (2 uint64)",
                "test.long (array) = [0, 1, 2, 3, 4, 5, 6, 7, ...] (12 uint32)",
            ]
            missing_lines = [e for e in expected if e not in out]
            rows = {
                "token_embd.weight": ("F32", "[64, 32]", "2048", "0"),
                "blk.0.attn_q.weight": ("F16", "[64, 64]", "4096", "8192"),
                "blk.0.ffn_gate.weight": ("BF16", "[64, 128]", "8192", "16384"),
                "blk.0.attn_k.weight": ("Q8_0", "[64, 64]", "4096", "32768"),
                "output.weight": ("Q4_0", "[64, 32]", "2048", "36864"),
                "scalar": ("F32", "[]", "1", "45056"),
            }
            for name, (typ, shape, elems, off) in rows.items():
                found = False
                for line in out.splitlines():
                    parts = line.split()
                    if parts and parts[-1] == name and typ in parts and shape in line and elems in parts and off in parts:
                        found = True
                if not found:
                    missing_lines.append(f"tensor row {name} {typ} {shape} {elems} {off}")
            check(f"{tag} inspect synthetic GGUF v3", rc == 0 and not missing_lines,
                  f"rc={rc} missing={missing_lines}\n{out}\n{err}")

            rc, out, err = r.run("inspect", aligned_path)
            check(f"{tag} inspect honours general.alignment=64",
                  rc == 0 and "alignment: 64" in out and f"tensor data offset: {aligned_offset}" in out,
                  f"rc={rc} expected offset {aligned_offset}\n{out}\n{err}")

            rc, out, err = r.run("inspect", big_path)
            check(f"{tag} inspect GGUF v2 spanning several 64 KiB chunks",
                  rc == 0 and "gguf version: 2" in out and "alignment: 64" in out
                  and f"tensor data offset: {big_offset}" in out and "(20000 string)" in out,
                  f"rc={rc} expected offset {big_offset}\n{out[:600]}\n{err}")

            negatives = [
                ("bad magic", bad_magic, "bad magic"),
                ("truncated metadata", truncated, "unexpected end of file"),
                ("truncated header", truncated_header, "unexpected end of file"),
                ("empty file", empty, "not a GGUF file"),
                ("unsupported version 1", v1, "unsupported GGUF version 1"),
                ("missing file", missing, "no such file"),
                ("directory", work, "is a directory"),
            ]
            for name, target, needle in negatives:
                rc, out, err = r.run("inspect", target)
                check(f"{tag} inspect {name} fails cleanly", rc == 1 and needle in err and out == "",
                      f"rc={rc} out={out!r} err={err!r}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print(f"gguf tests: {checks} checks, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
