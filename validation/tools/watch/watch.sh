#!/usr/bin/env bash
# Runs the Rust suite with GLMM_WATCH=1 on x86_64, plain wasm32-wasip1 and
# wasm32-wasip1 with simd128, then lists per target and class every check whose
# gap/band is above its watch level. See README.md.
set -uo pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd)
out=${1:-$root/target/watch}
case "$root$out" in *' '*) echo "watch.sh: paths with spaces are not supported" >&2; exit 2;; esac
mkdir -p "$out" && out=$(cd "$out" && pwd)
rm -f "$out"/{native,plain,simd}.log "$out"/{plain,simd}.tsv "$out/native.exit"
cd "$root/glmm-rs"
export CARGO_INCREMENTAL=0 GLMM_WATCH=1
# The helpers' own tests put gaps at 0.9 and 1.1 of a band on purpose.
skip=class_helper_

echo "native: running"
cargo test --no-fail-fast --features loop_advanced,counters,oracle-tests \
  -- --nocapture --skip "$skip" > "$out/native.log" 2>&1
echo $? > "$out/native.exit"
echo "native: cargo test exit $(cat "$out/native.exit")"

for v in plain simd; do
  if [ "$v" = simd ]; then rf="-C target-feature=+simd128" td=$root/target/wasm-simd; else rf="" td=$root/target/wasm; fi
  wasm=$(CARGO_TARGET_DIR=$td RUSTFLAGS="$rf" cargo test --lib --target wasm32-wasip1 --no-run \
    --message-format=json 2> "$out/${v}_build.log" | python3 -c '
import json, sys
for m in map(json.loads, sys.stdin):
    if m.get("reason") == "compiler-artifact" and m.get("executable"):
        print(m["executable"])' | tail -1)
  if [ -z "$wasm" ] || ! wasmtime compile "$wasm" -o "$out/$v.cwasm"; then
    echo "$v: build failed, see $out/${v}_build.log"
    continue
  fi
  run="wasmtime run --env GLMM_WATCH=1 --allow-precompiled --dir=. --dir=$root $out/$v.cwasm"
  comm -23 <($run --list | sed -n 's/: test$//p' | sort) \
           <($run --list --ignored | sed -n 's/: test$//p' | sort) | grep -v "$skip" > "$out/$v.tests"
  echo "$v: running $(wc -l < "$out/$v.tests") tests"
  # wasip1 aborts on a panic, so each test runs in its own process.
  rm -rf "$out/$v.out" && mkdir "$out/$v.out"
  export run out v
  xargs -P "$(nproc)" -I{} sh -c 'if $run --exact "{}" --test-threads=1 --nocapture > "$out/$v.out/{}" 2>&1;
    then echo "{}	pass"; else echo "{}	FAIL"; fi' < "$out/$v.tests" > "$out/$v.tsv"
  cat "$out/$v.out"/* > "$out/$v.log"
done

python3 - "$out" <<'EOF'
import math, re, sys
out = sys.argv[1]
# gap/band at the watch level: 1/100 of the band for EXACT, 1/10 elsewhere.
LEVEL = {"EXACT": 0.01, "SEARCH_SE": 0.1, "SEARCH_SE_OWN": 0.1, "SEARCH_NO_SE": 0.1, "DEVIANCE": 0.1}
watch = re.compile(r"WATCH (\S+) (\S+:\d+) (\S+)")
bad = False
for target in ("native", "plain", "simd"):
    try:
        text = open(f"{out}/{target}.log", errors="replace").read()
    except FileNotFoundError:
        text = ""
    if target == "native":
        # libtest closes each binary with "failures:" and one indented name per line.
        fails = [n for b in re.findall(r"^failures:\n((?:    \S+\n)+)", text, re.M) for n in b.split()]
    elif text:
        fails = [l.split("\t")[0] for l in open(f"{out}/{target}.tsv") if l.rstrip().endswith("FAIL")]
    else:
        fails = []
    worst = {}
    for cls, site, r in watch.findall(text):
        try:
            r = float(r)
        except ValueError:
            r = math.inf
        r = math.inf if math.isnan(r) else r  # a NaN gap is never below a level
        worst[(cls, site)] = max(r, worst.get((cls, site), -math.inf))
    print(f"\n== {target}: {len(worst)} sites read, {len(fails)} failing tests")
    if target == "native":
        # A binary that aborts prints no "failures:" list; its exit code still shows.
        print(f"  cargo test exit {open(f'{out}/native.exit').read().strip()}")
    for t in fails:
        print(f"  FAILED {t}")
    if not worst:
        print(f"  ERROR: no WATCH line read on {target}")
        bad = True
    for cls in sorted({c for c, _ in worst}):
        if cls not in LEVEL:
            print(f"  ERROR: class {cls} has no watch level")
            bad = True
            continue
        above = sorted(((r, s) for (c, s), r in worst.items() if c == cls and r > LEVEL[cls]), reverse=True)
        n = sum(c == cls for c, _ in worst)
        print(f"-- {target} {cls}: {len(above)} of {n} sites above {LEVEL[cls]} of the band")
        for r, s in above:
            print(f"  {r:.3e}  {s}")
sys.exit(1 if bad else 0)
EOF
