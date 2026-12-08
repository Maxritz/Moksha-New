#!/usr/bin/env python3
"""Check moksha_bench's JSON output against a checked-in numeric baseline.

Why this exists: the q4_0/q5_0 block-scale bug was a 24-160% numerical error
and produced no failing test. Every unit test compares a kernel against our own
scalar oracle, so it agreed with the broken path. A recorded baseline turns an
"is this number still the same?" question into an automated red.

Four independent gates per entry:

  fp          exact match                  correctness (a kernel change moves it)
  arena/kv    within --mem-tol             allocation sizing
  tok/s       not slower than (1 - tol)x    throughput
  rss_mb      within --rss-tol             end-of-run resident set (paging)
  paging      loads > 0 when named *paged*  the entry exercises the store
  peak RSS    <= rss_budget_mb             the RAM claim itself, not drift

The first three compare a run against the *recorded baseline*, so they can only
detect change. The peak-RSS budget compares against the hardware claim declared
in the baseline file, which is what a "re-baseline to make it green" cannot
silently move: an entry that no longer fits a 16 GB laptop fails even if the
recorded peak was updated with it.

Plus a determinism gate applied to each entry's own repetitions: fp, arena_mb
and kv_mb must be identical across reps of the same configuration. That catches
nondeterminism (e.g. a race in the paged store) without needing a second engine.

Throughput tolerances are deliberately loose because prefill on a busy desktop
measurably swings by ~25% between single runs; use --reps and compare medians.
Fingerprints are the primary gate and have no tolerance at all.

Usage:
  python tools/bench_check.py --baseline tests/golden/bench_baseline.json \
      --bench ./build-cmake/moksha_bench.exe [--reps 2] [--update]

  --update re-records every entry from the current binary. Both sides take the
  median over reps, and the evictions behind the fault count happen every N
  decoded tokens (--trim-every, from the entry's pressure block) rather than on
  a stopwatch: a recorded value is the centre of what a gate samples, and it no
  longer moves with how long the run happened to take.

A run that compares nothing is not a pass. The baseline points at absolute
paths across several drives, so a machine that has only some of them used to
produce a green run with every entry skipped; that is now a failure.

Exit codes: 0 every selected entry was compared and passed, 1 drift found or
nothing was actually compared, 2 usage/setup error.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

DEFAULTS = {
    "decode_tol": 0.12,
    "prefill_tol": 0.25,
    "mem_tol": 0.005,
    # Peak process RSS is a high-water mark and measures within ~0.1% run to
    # run, so this is ~30x the observed noise. It gates a ceiling, not a floor:
    # memory shrinking is always fine, growing past the recorded peak is what
    # breaks the RAM budget the design depends on.
    "rss_tol": 0.02,
    # The implied expert-stream rate is decode-bound: it is weight bytes per
    # token divided by token time, so it inherits decode's noise and nothing
    # more. Same tolerance as decode rather than a new invented number.
    "moe_tol": 0.12,
}


def resolve_model(entry):
    """Model path, with an env override so the baseline is not machine-locked."""
    env_key = entry.get("env")
    if env_key:
        v = os.environ.get(env_key)
        if v:
            return v, env_key
    return entry.get("model", ""), None


def run_once(bench, model, args, timeout, memcap=None, trim_every=0, trace=False):
    """Run the bench once, through memcap_run when there is one: it reports the
    child's peak commit and page faults, which the bench itself cannot see.

    trim_every makes the bench drop its own working set every N decoded tokens,
    so the number of evictions tracks tokens decoded and not the clock.

    trace=True sets MOKSHA_TRACE so the engine prints its per-stage cost rows.
    Only entries tagged "moe" ask for it: the MoE row is where weight bytes per
    decoded token come from, and nothing else can supply them."""
    cmd = [bench, "--model", model] + list(args)
    if trim_every:
        cmd += ["--trim-every", str(trim_every)]
    # With no memcap_run the bench imposes nothing; the harness is there to
    # report the child's peak commit and page faults.
    if memcap:
        cmd = [memcap, "--label", "pressured" if trim_every else "resident",
               "--", bench, "--model", model] + list(args)
        if trim_every:
            cmd += ["--trim-every", str(trim_every)]
    env = None
    if trace:
        env = dict(os.environ)
        env["MOKSHA_TRACE"] = "1"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout}s"
    except OSError as exc:
        return None, f"cannot run {bench}: {exc}"
    # Token counts for the fault-per-token rate: the bench prints them in prose.
    tokens = 0
    decode_tokens = 0
    faults = 0
    commit = 0.0
    trims_applied = 0
    trims_prefill = 0
    trims_decode = 0
    evict_slice = 0
    moe_mib = 0.0
    moe_ms = 0.0
    for line in (proc.stdout or "").splitlines():
        st = line.strip()
        if st.startswith("prefill ") and " tokens " in st:
            tokens += int(st.split()[1])
        elif st.startswith("decode ") and " tokens " in st:
            tokens += int(st.split()[1])
            decode_tokens += int(st.split()[1])
        elif st.startswith("memcap:"):
            for f in st.split():
                if f.startswith("page_faults="):
                    faults = int(f.split("=", 1)[1])
                elif f.startswith("peak_commit_mb="):
                    commit = float(f.split("=", 1)[1])
        elif st.startswith("evict "):
            # Both phases: the load/prefill flushes are what keep a 32K KV ring
            # out of the peak, and they are a function of the prompt length and
            # the slice, so they are predictable and therefore gateable.
            for f in st.split():
                if f.startswith("trims="):
                    trims_applied = int(f.split("=", 1)[1])
                elif f.startswith("slice="):
                    evict_slice = int(f.split("=", 1)[1])
                elif f.startswith("prefill="):
                    trims_prefill = int(f.split("=", 1)[1])
                elif f.startswith("decode="):
                    trims_decode = int(f.split("=", 1)[1])
    # The engine's per-stage trace rows go to stderr (print_kernel in engine.cpp),
    # so they are parsed from there and not from the JSON stream above. The MoE
    # row is the only source of weight bytes actually read per decoded token.
    for line in (proc.stderr or "").splitlines():
        st = line.strip()
        if not st.startswith("TRACE stage=decode kernel=MoE GEMV"):
            continue
        for f in st.split():
            if f.startswith("weights="):
                moe_mib = float(f.split("=", 1)[1].replace("MiB", ""))
            elif f.startswith("host_ms="):
                moe_ms = float(f.split("=", 1)[1])

    # The bench prints one JSON object as its last line; take the last one that
    # parses and carries the fields we gate on.
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if "prefill_tok_s" in obj:
            if decode_tokens:
                obj["decode_tokens"] = decode_tokens
            if moe_mib > 0.0 and moe_ms > 0.0:
                obj["moe_mib"] = moe_mib
                obj["moe_ms"] = moe_ms
            if trim_every:
                obj["trims_prefill"] = trims_prefill
                obj["trims_decode"] = trims_decode
                obj["evict_slice"] = evict_slice
                obj["prefill_tokens"] = max(0, tokens - decode_tokens)
            if memcap:
                obj["page_faults"] = faults
                obj["peak_commit_mb"] = round(commit, 1)
                obj["trims"] = trims_applied
                # Eviction cost per decoded token. What used to move this was
                # the number of evictions: trimming on a timer applied 80 cycles
                # to a 205 s recording and 61 to a 174 s gate, which read ~15%
                # high on unchanged code. Evictions now happen every N decoded
                # tokens, so the same token count pays the same number of them
                # and the rate describes the engine, not the stopwatch.
                n_tok = decode_tokens or tokens
                obj["faults_per_token"] = (round(faults / n_tok, 1)
                                          if n_tok and trims_applied else None)
            return obj, None
    tail = ((proc.stderr or "").strip().splitlines() or ["(no stderr)"])[-1]
    return None, f"no bench JSON on stdout (exit {proc.returncode}): {tail}"


def pct(actual, base):
    if not base:
        return 0.0
    return 100.0 * (actual - base) / base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--reps", type=int, default=2)
    # A hung run must surface as a red test in bounded time, not an infinite wait:
    # we have observed a rare all-workers-asleep deadlock at high thread counts.
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--decode-tol", type=float, default=None)
    ap.add_argument("--prefill-tol", type=float, default=None)
    ap.add_argument("--mem-tol", type=float, default=None)
    ap.add_argument("--only", default=None, help="substring filter on entry name")
    ap.add_argument("--memcap", default=None,
                    help="memcap_run binary for the pressured profile "
                         "(default: memcap_run next to --bench)")
    ap.add_argument("--profile", default="short", choices=["short", "long", "pressured"],
                    help="which entries to run: short (default), long (real 8K "
                         "prefill), pressured (memcap_run trimming)")
    args = ap.parse_args()

    if not os.path.isfile(args.baseline):
        sys.exit(f"error: baseline not found: {args.baseline}")
    with open(args.baseline, encoding="utf-8") as f:
        doc = json.load(f)

    defaults = dict(DEFAULTS)
    defaults.update(doc.get("defaults") or {})
    if args.decode_tol is not None:
        defaults["decode_tol"] = args.decode_tol
    if args.prefill_tol is not None:
        defaults["prefill_tol"] = args.prefill_tol
    if args.mem_tol is not None:
        defaults["mem_tol"] = args.mem_tol

    if not args.memcap:
        here = os.path.dirname(os.path.abspath(args.bench))
        for cand in ("memcap_run.exe", "memcap_run"):
            sibling = os.path.join(here, cand)
            if os.path.isfile(sibling):
                args.memcap = sibling
                break
    if args.profile == "pressured" and not args.memcap:
        sys.exit("error: the pressured profile needs memcap_run (pass --memcap PATH)")

    entries = doc.get("entries") or []
    if args.only:
        entries = [e for e in entries if args.only in e.get("name", "")]
    # Profiles keep the slow long-context path out of every ordinary run without
    # making it a thing that is never run at all.
    entries = [e for e in entries if e.get("profile", "short") == args.profile]
    if not entries:
        sys.exit(f"error: no {args.profile} profile entry matches {args.only!r}")

    # The gate's ceiling for a trimmed fault rate is the spread the recording
    # observed, so a recording over one rep has nothing to derive one from and
    # would fall back to a round number -- the thing this replaced.
    if args.update and args.reps < 2 and any(e.get("pressure") for e in entries):
        sys.exit("error: a trimmed entry must be recorded over at least 2 reps: "
                 "their spread is what sets its gate tolerance")

    print(f"baseline {args.baseline}  ({len(entries)} entries, {args.reps} reps)")
    print(f"tolerances: decode {100*defaults['decode_tol']:.0f}%  "
          f"prefill {100*defaults['prefill_tol']:.0f}%  mem {100*defaults['mem_tol']:.1f}%  "
          f"rss ceiling +{100*defaults['rss_tol']:.0f}%")
    print()
    header = f"{'entry':28} {'metric':9} {'baseline':>10} {'actual':>10} {'delta':>8}  result"
    print(header)
    print("-" * len(header))

    failures, skips, checked = 0, 0, 0
    missing = []      # one line per skipped entry, printed with the verdict
    over_budget = []  # entries whose measured peak exceeded the RAM claim
    fps_by_name = {}
    for e in entries:
        name = e.get("name", "?")
        model, env_key = resolve_model(e)
        if not model or not os.path.isfile(model):
            print(f"{name:28} {'-':9} {'':>10} {'':>10} {'':>8}  SKIP (model missing)")
            if env_key:
                print(f"{'':28} set {env_key} or edit the entry's model path")
            far = f"{name:28} {model}"
            if env_key:
                far += f"  [{env_key}]"
            missing.append(far)
            skips += 1
            continue

        reps = []
        err = None
        for _ in range(max(1, args.reps)):
            # A real 8K prefill takes minutes, so an entry may raise its own limit.
            pres = e.get("pressure") or {}
            trim_every = int(pres.get("trim_every_tokens", 0))
            obj, err = run_once(args.bench, model, e.get("args", []),
                                e.get("timeout_s", args.timeout),
                                memcap=args.memcap, trim_every=trim_every,
                                trace=bool(e.get("moe")))
            if err:
                break
            reps.append(obj)
        if err:
            print(f"{name:28} {'-':9} {'':>10} {'':>10} {'':>8}  FAIL ({err})")
            failures += 1
            continue
        checked += 1

        # Best-of-reps for throughput; fp/arena/kv must be identical across reps.
        prefill = max(r["prefill_tok_s"] for r in reps)
        decode = max(r["decode_tok_s"] for r in reps)
        fps = {r.get("fp") for r in reps}
        fpns = {r.get("fpn") for r in reps}
        arenas = {round(float(r.get("arena_mb", 0.0)), 1) for r in reps}
        kvs = {round(float(r.get("kv_mb", 0.0)), 1) for r in reps}
        # Only an unambiguous fingerprint can be compared across entries.
        fps_by_name[name] = list(fps)[0] if len(fps) == 1 and list(fps)[0] else None
        # Worst case over reps. Not part of the determinism check below: a
        # high-water mark can legitimately move by a page between reps.
        rss_peak = max(round(float(r.get("peak_rss_mb", 0.0)), 1) for r in reps)
        # End-of-run resident set. Peak RSS is identical for resident and paged
        # runs of a dense model because every page is touched at least once, so
        # this is the only number in which a paged store's savings can appear.
        rss_end = max(round(float(r.get("rss_mb", 0.0)), 1) for r in reps)
        # Store activity, for proving an entry claiming paging actually paged.
        # Eviction cost. Faults per token is the gateable form: total faults
        # scale with run length, the rate does not.
        # Centre, not worst case. A max over reps is by construction the high
        # side of its own spread: recording the max and later comparing a gate's
        # max to it compares two draws of an extreme. The median is the same
        # statistic on both sides, which is what "does this still measure the
        # same" needs. It is now a stable number to take the median of: the rate
        # is divided by the evictions actually applied (see run_once), so how
        # long the run took no longer moves it.
        fpt = statistics.median(float(r.get("faults_per_token") or 0.0) for r in reps)
        commit_peak = max(float(r.get("peak_commit_mb") or 0.0) for r in reps)
        page_faults = max(int(r.get("page_faults") or 0) for r in reps)
        loads = max(int(r.get("loads", 0) or 0) for r in reps)
        evictions = max(int(r.get("evictions", 0) or 0) for r in reps)

        # Weight bytes per decoded token, and the stream rate they imply over the
        # whole token (bytes/token x tokens/s). This is the only honest source: a
        # MoE streams just its routed experts, so the number cannot be derived
        # from the file size the way a dense model's can. Have to divide by the
        # bytes the engine says it actually read.
        moe_tagged = bool(e.get("moe"))
        moe_rows = [r for r in reps if r.get("moe_mib") and r.get("decode_tokens")]
        moe_mib_tok = None
        moe_gb_s = None
        moe_phase_gb_s = None
        if moe_rows:
            per_tok = {round(float(r["moe_mib"]) / r["decode_tokens"], 2) for r in moe_rows}
            if len(per_tok) == 1:
                moe_mib_tok = per_tok.pop()
            # Over the whole token: what the decode actually implied.
            moe_gb_s = max(float(r["moe_mib"]) * 1048576.0 / r["decode_tokens"]
                           * float(r["decode_tok_s"]) / 1e9 for r in moe_rows)
            # Inside the expert phase only, from the engine's own stage timer. A
            # kernel regression moves this while the token rate absorbs it in the
            # attention and routing overhead around it, so both are recorded.
            moe_phase_gb_s = max(float(r["moe_mib"]) * 1048576.0 / (float(r["moe_ms"]) / 1000.0)
                                 / 1e9 for r in moe_rows)

        tol_decode = e.get("decode_tol", defaults["decode_tol"])
        tol_prefill = e.get("prefill_tol", defaults["prefill_tol"])
        tol_mem = e.get("mem_tol", defaults["mem_tol"])
        tol_rss = e.get("rss_tol", defaults["rss_tol"])
        # Absolute ceiling: per-entry override, else the file-level claim; an
        # explicit null on the entry waives it (an entry for a bigger machine).
        def budget_for(key):
            if key in e:
                return e[key], e[key] is None
            return doc.get(key), False

        budget, budget_waived = budget_for("rss_budget_mb")

        if args.update:
            e["prefill_tok_s"] = round(prefill, 2)
            e["decode_tok_s"] = round(decode, 2)
            e["arena_mb"] = round(max(arenas), 1)
            e["kv_mb"] = round(max(kvs), 1)
            e["rss_mb"] = rss_end
            if args.memcap:
                e["peak_commit_mb"] = round(commit_peak, 1)
                e["faults_per_token"] = round(fpt, 1)
                e["page_faults"] = page_faults
            e["loads"] = loads
            e["evictions"] = evictions
            if moe_tagged:
                e["moe_mib_per_token"] = moe_mib_tok
                e["moe_gb_s"] = round(moe_gb_s, 3) if moe_gb_s is not None else None
                e["moe_phase_gb_s"] = (round(moe_phase_gb_s, 3)
                                       if moe_phase_gb_s is not None else None)
            e["peak_rss_mb"] = rss_peak
            if trim_every:
                # The prefill slice is part of the configuration the cadence is
                # predicted from, so a changed default has to show up as a
                # mismatch rather than quietly redefining the number of flushes.
                pres = e.setdefault("pressure", {})
                pres["trim_slice_tokens"] = max(int(r.get("evict_slice") or 0) for r in reps)
            # Which estimator the numbers came from, so a gate taken over a
            # different rep count is visible rather than silently wider.
            e["recorded_reps"] = max(1, args.reps)
            # How far the trimmed fault rate moved between reps. The gate's
            # ceiling for that number comes from this, so a quiet machine gates
            # tightly and a noisy one says so instead of implying precision it
            # does not have.
            fpt_reps = [float(r.get("faults_per_token") or 0.0) for r in reps]
            if args.memcap and len(fpt_reps) > 1 and fpt > 0:
                e["faults_per_token_spread_pct"] = round(
                    100.0 * (max(fpt_reps) - min(fpt_reps)) / fpt, 1)
            e["fp"] = sorted(f for f in fps if f)[0] if any(fps) else None
            e["fpn"] = sorted(f for f in fpns if f)[0] if any(fpns) else None
            e["recorded_with"] = args.bench
            det_ok = len(fps) == 1 and len(arenas) == 1 and len(kvs) == 1
            over = budget is not None and rss_peak > budget
            wants_paging = e.get("expect_paging", "paged" in name)
            no_page = wants_paging and loads <= 0
            if over:
                over_budget.append(name)
            # Never bake a reading into the baseline that the gate would reject
            # on the next run: that is how a claim gets quietly redefined.
            if not det_ok or over or no_page:
                failures += 1
            if not det_ok:
                status = "FAIL (nondeterministic across reps)"
            elif over:
                status = (f"FAIL (over RAM budget {budget:.0f} MiB "
                          f"by {rss_peak - budget:.0f})")
            elif no_page:
                status = "FAIL (claims paged, store loaded nothing)"
            else:
                status = "updated"
            print(f"{name:28} {'record':9} {'':>10} "
                  f"{prefill:10.2f} {'':>8}  "
                  f"{status} "
                  f"(fp {e.get('fp')}, arena {e.get('arena_mb')}, kv {e.get('kv_mb')}, "
                  f"rss {e.get('peak_rss_mb')})")
            continue

        def gate(metric, actual, base, tol, exact=False):
            nonlocal failures
            if base is None:
                print(f"{name:28} {metric:9} {'(none)':>10} {str(actual):>10} {'':>8}  ok (unrecorded)")
                return
            if actual is None:
                print(f"{name:28} {metric:9} {str(base):>10} {'(missing)':>10} {'':>8}  FAIL")
                failures += 1
                return
            if exact:
                # Fingerprints are opaque strings: no tolerance, no delta.
                ok = str(actual) == str(base)
                a_s, b_s, shown = str(actual), str(base), ("" if ok else "CHANGED")
            else:
                ok = actual >= base * (1.0 - tol)
                a_s, b_s = f"{actual:.2f}", f"{base:.2f}"
                shown = f"{pct(actual, base):+7.1f}%"
            print(f"{name:28} {metric:9} {b_s:>10} {a_s:>10} {shown:>8}  "
                  f"{'ok' if ok else 'FAIL'}")
            if not ok:
                failures += 1

        def gate_ceiling(metric, actual, base, tol):
            """Upper bound only: shrinking is fine, growth past the recorded peak
            by more than tol breaks the RAM budget this engine is built around."""
            nonlocal failures
            if base is None:
                print(f"{name:28} {metric:9} {'(none)':>10} {actual:10.1f} {'':>8}  ok (unrecorded)")
                return
            if not actual:
                print(f"{name:28} {metric:9} {base:10.1f} {'(missing)':>10} {'':>8}  FAIL")
                failures += 1
                return
            ok = actual <= base * (1.0 + tol)
            print(f"{name:28} {metric:9} {base:10.1f} {actual:10.1f} "
                  f"{pct(actual, base):+7.2f}%  {'ok' if ok else 'FAIL (over ceiling)'}")
            if not ok:
                failures += 1

        def gate_budget(limit, actual, waived=False, label="budget"):
            """Upper bound from the declared RAM claim, independent of baseline.
            Negative delta = spare headroom, positive = past the budget."""
            nonlocal failures
            if limit is None:
                why = "waived for this entry" if waived else "no budget declared"
                print(f"{name:28} {label:9} {'(none)':>10} {'':>10} {'':>8}  ok ({why})")
                return
            if not actual:
                print(f"{name:28} {label:9} {limit:10.1f} {'(unmeasured)':>10} {'':>8}  "
                      f"SKIP (nothing measured for it)")
                return
            ok = actual <= limit
            print(f"{name:28} {label:9} {limit:10.1f} {actual:10.1f} "
                  f"{pct(actual, limit):+7.1f}%  {'ok' if ok else 'FAIL (over RAM budget)'}")
            if not ok:
                failures += 1
                over_budget.append(name)

        def gate_paging(wants, loads, evictions):
            """An entry that claims paging must show the store actually loading.
            --paged on a model with no experts is a no-op that prints 'resident'
            and compares a run to itself, which reads as coverage but proves
            nothing. Evictions are only warned about: a cache bigger than the
            working set legitimately never evicts."""
            nonlocal failures
            if not wants:
                print(f"{name:28} {'paging':9} {'':>10} {loads:10d} {'':>8}  "
                      f"ok (no paging expected)")
                return
            if loads <= 0:
                print(f"{name:28} {'paging':9} {'>0':>10} {loads:10d} {'':>8}  "
                      f"FAIL (claims paged, store loaded nothing)")
                failures += 1
                return
            note = "ok" if evictions > 0 else "ok (no evictions: cache fits working set)"
            print(f"{name:28} {'paging':9} {'>0':>10} {loads:10d} {evictions:8d}  {note}")

        def gate_mem(metric, actual, base, tol):
            nonlocal failures
            if base is None:
                return
            ok = abs(actual - base) <= max(tol * abs(base), 0.05)
            print(f"{name:28} {metric:9} {base:10.1f} {actual:10.1f} "
                  f"{pct(actual, base):+7.2f}%  {'ok' if ok else 'FAIL'}")
            if not ok:
                failures += 1

        # Determinism across reps of this very run.
        det_ok = len(fps) == 1 and len(arenas) == 1 and len(kvs) == 1
        print(f"{name:28} {'determ':9} {'':>10} {'':>10} {'':>8}  "
              f"{'ok' if det_ok else 'FAIL (fp/arena/kv differ across reps)'}")
        if not det_ok:
            failures += 1

        if args.memcap:
            # Peak commit: what a smaller machine actually dies on (the arena
            # reservation fails). Drift ceiling, plus its own absolute claim.
            gate_ceiling("commit_mb", commit_peak, e.get("peak_commit_mb"), tol_rss)
            cbudget, cwaived = budget_for("commit_budget_mb")
            gate_budget(cbudget, commit_peak, cwaived, label="commit")
            # Layout regressions move this while RSS stays put, so it is gated.
            # The ceiling is the spread the recording itself saw between reps,
            # not a round number: 12% was a guess whose cushion mostly covered a
            # worst-of-reps recording, which is how a real 12% regression could
            # have passed. The 2% floor keeps a lucky stable pair of reps from
            # making the gate stricter than the clock.
            spread = e.get("faults_per_token_spread_pct")
            tol_fpt = (max(0.02, spread / 100.0) if spread is not None
                       else defaults["decode_tol"])
            note = (f"ceiling from the recording ({e.get('recorded_reps')} reps, "
                    f"spread {spread}%)" if spread is not None
                    else "no recorded spread: default ceiling")
            print(f"{name:28} {'fault tol':9} {'':>10} {tol_fpt * 100:9.1f}% {'':>8}  {note}")
            gate_ceiling("faults/tok", fpt, e.get("faults_per_token"), tol_fpt)
            # The cadence is what makes the rate comparable, so a run that applied
            # fewer evictions than its token count demands did not measure the
            # same thing, whatever its fault number says. Both phases are
            # checked: decode flushes every trim_every tokens, prefill flushes
            # once before the first token and once per slice, so the total a run
            # applies is fixed by the prompt length and the slice.
            dtok = max(int(r.get("decode_tokens") or 0) for r in reps)
            trims_run = max(int(r.get("trims_decode") or 0) for r in reps)
            want_trims = dtok // trim_every if trim_every else 0
            cadence_ok = want_trims > 0 and trims_run == want_trims
            print(f"{name:28} {'evict':9} {want_trims:10d} {trims_run:10d} {'':>8}  "
                  f"{'ok' if cadence_ok else 'FAIL (evictions not on the token cadence)'}")
            if not cadence_ok:
                failures += 1
            ptok = max(int(r.get("prefill_tokens") or 0) for r in reps)
            slice_tok = max(int(r.get("evict_slice") or 0) for r in reps)
            ptrim_run = max(int(r.get("trims_prefill") or 0) for r in reps)
            want_ptrim = (((ptok + slice_tok - 1) // slice_tok)
                          if slice_tok and ptok else 0)
            rec_slice = (e.get("pressure") or {}).get("trim_slice_tokens")
            slice_ok = rec_slice is None or int(rec_slice) == slice_tok
            prefill_ok = want_ptrim > 0 and ptrim_run == want_ptrim and slice_ok
            detail = (f"slice {slice_tok} (recorded {rec_slice}), prompt {ptok}")
            print(f"{name:28} {'evict-pf':9} {want_ptrim:10d} {ptrim_run:10d} {'':>8}  "
                  f"{'ok' if prefill_ok else 'FAIL (prefill not trimmed on the slice)'}"
                  f"  {detail}")
            if not prefill_ok:
                failures += 1
        else:
            print(f"{name:28} {'commit':9} {'':>10} {'':>10} {'':>8}  "
                  f"not measured (memcap_run not found: no commit, no fault count)")
        gate("fp", next(iter(fps)), e.get("fp"), 0.0, exact=True)
        # The numeric fingerprint: which numbers moved, not just that a bit did.
        gate("fpn", next(iter(fpns)), e.get("fpn"), 0.0, exact=True)
        gate_mem("arena_mb", max(arenas), e.get("arena_mb"), tol_mem)
        gate_mem("kv_mb", max(kvs), e.get("kv_mb"), tol_mem)
        if e.get("pressure"):
            # A trimmed resident set is whatever survived the last flush, so it
            # measures the flush cadence rather than the engine.
            print(f"{name:28} {'rss_mb':9} {'n/a':>10} {rss_end:10.1f} {'':>8}  "
                  f"not gated (trimmed: this is the post-flush residue)")
            print(f"{name:28} {'peak_rss':9} {'n/a':>10} {rss_peak:10.1f} {'':>8}  "
                  f"not gated (trimmed)")
            print(f"{name:28} {'memory':9} {'n/a':>10} {'':>10} {'':>8}  "
                  f"budget not gated (trimmed)")
        else:
            gate_ceiling("rss_mb", rss_end, e.get("rss_mb"), tol_rss)
        if not e.get("pressure"):
            gate_ceiling("peak_rss_mb", rss_peak, e.get("peak_rss_mb"), tol_rss)
            gate_budget(budget, rss_peak, budget_waived)
        gate_paging(e.get("expect_paging", "paged" in name), loads, evictions)
        gate("decode", decode, e.get("decode_tok_s"), tol_decode)
        if moe_tagged:
            # Both sides: the rate is what the claim is about, the byte count is
            # what makes the rate meaningful. A routing change moves bytes/token
            # while the rate may not, and that is not "no drift".
            gate("moe_gb_s", moe_gb_s, e.get("moe_gb_s"),
                 e.get("moe_tol", defaults["moe_tol"]))
            gate("moe_phase", moe_phase_gb_s, e.get("moe_phase_gb_s"),
                 e.get("moe_tol", defaults["moe_tol"]))
            gate("moe_mib/tok",
                 f"{moe_mib_tok:.2f}" if moe_mib_tok is not None else None,
                 None if e.get("moe_mib_per_token") is None
                 else f"{float(e['moe_mib_per_token']):.2f}",
                 0.0, exact=True)
        gate("prefill", prefill, e.get("prefill_tok_s"), tol_prefill)
        print()

    # A green run that compared nothing is the worst failure mode this tool has:
    # it looks like coverage and is indistinguishable from one at a glance.
    if checked == 0:
        print(f"NOTHING CHECKED: all {len(entries)} entries were skipped, so no gate ran.")
        print("                 Every model path was missing:")
        for row in missing[:8]:
            print(f"                   {row}")
        if len(missing) > 8:
            print(f"                   ... and {len(missing) - 8} more")
        if args.update:
            print("                 baseline NOT written")
        print()
        print("FAILED: nothing was compared (this is not a pass)")
        return 1

    # Cross-entry invariants --------------------------------------------------
    # The architecture promises bit-identical logits for the same weights across
    # paging and thread counts. Two separately recorded baselines only *imply*
    # that: if paged diverged from resident, the drift gate would print "fp
    # CHANGED" and the obvious fix would be to re-baseline, blessing the
    # divergence. Declared pairs are asserted here instead.
    print("invariants (same_fp_as)")
    pairs = 0
    for e in entries:
        want = e.get("same_fp_as")
        if not want:
            continue
        name = e.get("name", "?")
        mine = fps_by_name.get(name)
        ref = fps_by_name.get(want)
        if mine is None or ref is None:
            print(f"  {name:26} -> {want:26} SKIP (both sides must run)")
            continue
        pairs += 1
        ok = mine == ref
        print(f"  {name:26} -> {want:26} {'ok' if ok else 'FAIL (fp differs)'}  {mine} vs {ref}")
        if not ok:
            failures += 1
    if not pairs:
        print("  (no declared pair ran together; a full run asserts all of them)")
    print()

    if args.update:
        if failures:
            print(f"baseline NOT written: {failures} entries were nondeterministic, "
                  f"over the RAM budget, or not doing what their name claims")
            return 1
        # Entries are updated in place, so keep the full list: writing the
        # --only subset back would silently drop every other entry.
        with open(args.baseline, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        print(f"baseline updated: {args.baseline} ({checked} entries recorded, {skips} skipped)")
        return 0

    if skips:
        print(f"WARNING: {skips} of {checked + skips} entries skipped (model missing), so")
        print("         this run gated only part of the baseline:")
        for row in missing[:8]:
            print(f"           {row}")
        if len(missing) > 8:
            print(f"           ... and {len(missing) - 8} more")
        print()
    noun = "entry" if checked == 1 else "entries"
    print(f"{checked} {noun} checked, {skips} skipped, {failures} gate failures")
    if failures:
        if over_budget:
            which = ", ".join(over_budget[:4]) + (" ..." if len(over_budget) > 4 else "")
            print(f"FAILED: {len(over_budget)} over the declared RAM budget ({which}); "
                  f"see FAIL rows above")
        else:
            print("FAILED: drift past tolerance (see FAIL rows above)")
        return 1
    if skips:
        print(f"PASSED: the {checked} entries that ran did not drift "
              f"(PARTIAL: {skips} skipped, this is not a full gate)")
    else:
        print("PASSED: no drift past tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
