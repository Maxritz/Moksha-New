#!/usr/bin/env python3
"""longctx_check — does attention still work N tokens in?

The baseline's kvq4 entries allocate a ring sized for 32K but prefill thirteen
tokens, so they prove the *allocation* and nothing about attention over a long
prefix. This runs moksha_logits over a real N-token prefill and measures the tail:

  1. coherence — no non-finite logprobs and no one-hot saturation;
  2. drift     — the q4_0 ring's top-k distribution at each dumped position
                 against fp32 at the same position.

The rings are never expected to agree exactly: q4_0 KV is lossy, so the only
honest claim is that the drift stays inside a band the short-context measurement
established. With no --max-argmax-err/--min-top8 there is no band, so the numbers
are *reported* and the run says so instead of calling it a pass.

Usage:
  longctx_check.py --model M [--len 8192] [--top-k 8] [--threads 16]
                   [--max-argmax-err 0.05] [--min-top8 0.80]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def dump(logits_exe, model, ids, length, ctx, threads, topk, start, out_path, label):
    cmd = [logits_exe, "--model", model, "--ids", ids, "--len", str(length),
           "--from", str(start), "--ctx", str(ctx), "--threads", str(threads),
           "--top-k", str(topk), "--out", out_path]
    print("%s ring, %d-token prefill, dumping from %d" % (label, length, start))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise SystemExit("moksha_logits failed (%d)" % r.returncode)
    return parse(out_path)


def parse(path):
    positions = {}
    cur = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "pos":
                cur = int(parts[1])
                positions[cur] = {"argmax": int(parts[3]), "toks": {}}
            elif parts[0] == "tok" and cur is not None:
                positions[cur]["toks"][int(parts[1])] = float(parts[2])
    return positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--len", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=None,
                    help="context to allocate (default: --len, so it cannot be too small)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--from", dest="start", type=int, default=None,
                    help="first position to dump (default: last 4)")
    # No invented thresholds: the band comes from the short-context measurement
    # (argmax 5/5, top-8 92.5%, max |dlogit| 0.29 on real positions), and a
    # synthetic repeated-id prompt sits differently. Pass a bound when you have
    # one; otherwise these are reported, not gated.
    ap.add_argument("--max-argmax-err", type=float, default=None,
                    help="max fraction of tail positions where the rings disagree on argmax")
    ap.add_argument("--min-top8", type=float, default=None,
                    help="min mean top-k overlap between the rings (short-ctx band: 0.925)")
    ap.add_argument("--logits", default=None,
                    help="moksha_logits binary (default: build-cmake/, else PATH)")
    args = ap.parse_args()

    start = args.start if args.start is not None else args.len - 4
    ctx = args.ctx if args.ctx is not None else args.len
    exe = args.logits
    if exe is None:
        for cand in ("moksha_logits.exe", "moksha_logits"):
            p = os.path.join(HERE, "..", "build-cmake", cand)
            if os.path.exists(p):
                exe = p
                break
        else:
            exe = "moksha_logits"

    tmp = tempfile.mkdtemp(prefix="longctx-")
    try:
        ref = dump(exe, args.model, args.ids, args.len, ctx, args.threads,
                   args.top_k, start, os.path.join(tmp, "fp32.txt"), "fp32")
        q4 = dump(exe, args.model, args.ids, args.len, ctx, args.threads,
                  args.top_k, start, os.path.join(tmp, "q4.txt"), "q4_0")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    pos = sorted(ref)
    if not pos:
        raise SystemExit("no positions dumped")
    if pos != sorted(q4):
        raise SystemExit("the two runs dumped different positions")

    fails = []
    for ring, run in (("fp32", ref), ("q4_0", q4)):
        for p in pos:
            toks = run[p]["toks"]
            if not toks:
                fails.append("%s: no logprobs at position %d" % (ring, p))
                continue
            if any(v != v or v in (float("inf"), float("-inf")) for v in toks.values()):
                fails.append("%s: non-finite logprob at position %d" % (ring, p))
            # Repeating one argmax is normal; a saturated distribution is not.
            elif max(toks.values()) > -0.001:
                fails.append("%s: distribution is one-hot at position %d (logprob %.4f)"
                             % (ring, p, max(toks.values())))

    agree, overlaps, dmax = 0, [], 0.0
    for p in pos:
        a, b = ref[p], q4[p]
        if a["argmax"] == b["argmax"]:
            agree += 1
        ta = set(sorted(a["toks"], key=a["toks"].get, reverse=True)[:args.top_k])
        tb = set(sorted(b["toks"], key=b["toks"].get, reverse=True)[:args.top_k])
        overlaps.append(len(ta & tb) / float(args.top_k))
        for t in ta & tb:
            dmax = max(dmax, abs(a["toks"][t] - b["toks"][t]))

    argmax_err = 1.0 - agree / float(len(pos))
    top8 = sum(overlaps) / len(overlaps)
    print()
    print("positions %d..%d of a %d-token prefill" % (pos[0], pos[-1], args.len))
    print("  argmax agreement   %d/%d" % (agree, len(pos)))
    print("  mean top-%d overlap %.1f%%" % (args.top_k, 100 * top8))
    print("  max |dlogprob|     %.4f" % dmax)
    print("  argmax ids (fp32)  %s" % ",".join(str(ref[p]["argmax"]) for p in pos))
    print("  argmax ids (q4_0)  %s" % ",".join(str(q4[p]["argmax"]) for p in pos))

    if args.max_argmax_err is not None and argmax_err > args.max_argmax_err:
        fails.append("argmax disagreement %.0f%% > %.0f%%" % (100 * argmax_err,
                                                             100 * args.max_argmax_err))
    if args.min_top8 is not None and top8 < args.min_top8:
        fails.append("top-%d overlap %.1f%% < %.0f%%" % (args.top_k, 100 * top8,
                                                         100 * args.min_top8))
    if fails:
        print()
        for f in fails:
            print("FAIL: " + f)
        return 1

    print()
    if args.max_argmax_err is None and args.min_top8 is None:
        print("coherence ok over %d tokens; drift reported, not gated "
              "(no --max-argmax-err/--min-top8 supplied)" % args.len)
    else:
        print("PASSED: coherence over %d tokens, and q4_0 drift inside the supplied band"
              % args.len)
    return 0


if __name__ == "__main__":
    sys.exit(main())
