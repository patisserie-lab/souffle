#!/usr/bin/env bash
# Runs all souffle tests: float16 unit tests (native -O2 and vitac run) and
# the GGUF CLI tests (tests/test_gguf.py, native -O2 and vitac run).
#   VITAC=/path/to/vitac tests/run_tests.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$HERE/.."
VITAC="${VITAC:-/workspace/vita/target/release/vitac}"
export VITAC
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
fail=0

# Modules resolve relative to the importing file, so tests run next to src/.
cp "$ROOT"/src/*.vita "$WORK/"
cp "$HERE"/test_float16.vita "$WORK/"

want_ref="$(tr -d '[:space:]' < "$ROOT/VITA_REF")"; want_ref="${want_ref:0:7}"
got_ref="$(grep -o '"[0-9a-f]\{7\}"' "$ROOT/src/version.vita" | head -1 | tr -d '"')"
if [ "$got_ref" = "$want_ref" ]; then echo "ok   version::vita_ref() $got_ref matches VITA_REF"
else echo "FAIL version::vita_ref() is '$got_ref', VITA_REF starts with '$want_ref'"; fail=1; fi

echo "== test_float16: native -O2"
if "$VITAC" -O2 "$WORK/test_float16.vita" -o "$WORK/test_float16"; then
  "$WORK/test_float16" || fail=1
else fail=1; fi
echo "== test_float16: vitac run"
"$VITAC" run "$WORK/test_float16.vita" || fail=1

echo "== test_gguf.py"
python3 "$HERE/test_gguf.py" || fail=1

echo "== test_gguf_edges.py"
python3 "$HERE/test_gguf_edges.py" || fail=1

if [ "$fail" = 0 ]; then echo "all tests passed"; else echo "TESTS FAILED"; fi
exit $fail
