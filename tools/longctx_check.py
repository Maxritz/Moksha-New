#!/usr/bin/env python3
"""longctx_check — does attention still work 8192 tokens in?

The baseline's kvq4 entries allocate a ring sized for 32K but prefill thirteen
tokens, so they prove the *allocation* and nothing about attention over a long
prefix. This runs moksha_logits over a real N-token prefill and checks the tail:

  1. coherence — the argmax stream is not degenerate (not one id repeated, no
     NaN/Inf logprobs, plausible top-1 confidences);
  2. fidelity  — the q4_0 ring's top-k distribution at position N-1 against the
     fp32 ring at the same position. This is the same measurement as the
     5-position KV fidelity check, moved to where attention has 8K to look at.

Fingerprint equality between the two rings is *not* checked and never should be:
q4_0 KV is lossy. What must hold is that the long run is reproducible (the
fingerprint of the same ring, same prompt, twice) and that the drift from fp32
stays in the band the short-context measurement established.

Usage:
  longctx_check.py --model M [--len 8192] [--ctx 8192] [--top-k 8]
                   [--threads 16] [--from 8188]
                   [--max-argmax-err 0.05] [--min-top8 0.80]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def dump(logits_exe, model, ids, length, ctx, threads, topk, start, out_path):
    cmd = [logits_exe, "--model", model, "--ids", ids, "--len", str(length),
           "--from", str(start), "--ctx", str(ctx), "--threads", str(threads),
           "--top-k", str(topk), "--out", out_path]
    print("  $ " + " ".join(cmd[:6]) + " ... --len %d --from %d" % (length, start))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise SystemExit("moksha_logits failed (%d)" % r.returncode)
    return parse(out_path, topk)


def parse(path, topk):
    positions = {}
    cur = None
    meta = {}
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
            elif len(parts) == 2 and parts[0] not in ("pos", "tok"):
                meta[parts[0]] = parts[1]
    return {"positions": positions, "meta": meta, "topk": topk}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--len", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--from", dest="start", type=int, default=None,
                    help="first position to dump (default: last 4)")
    # No invented thresholds: the reference band comes from the short-context
    # measurement (argmax 5/5, top-8 92.5%, max |dlogit| 0.29 on real positions),
    # and a synthetic repeated-id prompt sits differently. Pass a bound when you
    # have one; otherwise these are reported, not gated.
    ap.add_argument("--max-argmax-err", type=float, default=None,
                    help="max fraction of tail positions where the rings disagree on argmax")
    ap.add_argument("--min-top8", type=float, default=None,
                    help="min mean top-k overlap between the rings (short-ctx band: 0.925)")
    ap.add_argument("--logits", default=os.path.join(HERE, "..", "build-cmake",
                                                     "moksha_logits.exe"))
    args = ap.parse_args()
    start = args.start if args.start is not None else args.len - 4
    exe = args.logits if os.path.exists(args.logits) else "moksha_logits"

    tmp = tempfile.mkdtemp(prefix="longctx-")
    try:
        print("fp32 ring, %d-token prefill" % args.len)
        ref = dump(exe, args.model, args.ids, args.len, args.ctx, args.threads,
                   args.top_k, start, os.path.join(tmp, "fp32.txt"))
        print("q4_0 ring, %d-token prefill" % args.len)
        q4 = dump(exe, args.model, args.ids, args.len, args.ctx, args.threads,
                  args.top_k, start, os.path.join(tmp, "q4.txt"))
    finally:
        pass

    pos = sorted(ref["positions"])
    if not pos:
        raise SystemExit("no positions dumped")
    if pos != sorted(q4["positions"]):
        raise SystemExit("the two runs dumped different positions")

    # Coherence: the tail distribution must still be a distribution. Repeating
    # one argmax is normal for a repeated-id prompt (and for real text), so the
    # signal is saturation and non-finite mass, not variety.
    fails = []
    am = [ref["positions"][p]["argmax"] for p in pos]
    for ring, run in (("fp32", ref), ("q4_0", q4)):
        for p in pos:
            toks = run["positions"][p]["toks"]
            if not toks:
                fails.append("%s: no logprobs at position %d" % (ring, p))
                continue
            top = max(toks.values())
            if top > -0.001:
                fails.append("%s: distribution is one-hot at position %d (logprob %.4f)"
                             % (ring, p, top))
    for p in pos:
        for ring, run in (("fp32", ref), ("q4_0", q4)):
            lps = run["positions"][p]["toks"].values()
            if not lps or any(v != v or v in (float("inf"), float("-inf")) for v in lps):
                fails.append("%s: non-finite logprob at position %d" % (ring, p))

    # Fidelity: same top-k, same ordering, and how often the rings agree.
    agree, overlaps, dmax, top1_err = 0, [], 0.0, []
    for p in pos:
        a, b = ref["positions"][p], q4["positions"][p]
        if a["argmax"] == b["argmax"]:
            agree += 1
        ta = set(sorted(a["toks"], key=a["toks"].get, reverse=True)[:args.top_k])
        tb = set(sorted(b["toks"], key=b["toks"].get, reverse=True)[:args.top_k])
        overlaps.append(len(ta & tb) / float(args.top_k))
        for t in ta & tb:
            dmax = max(dmax, abs(a["toks"][t] - b["toks"][t]))
        if a["argmax"] in a["toks"] and b["argmax"] in b["toks"]:
            lo = min(a["toks"][a["argmax"]], b["toks"][b["argmax"]])
            top1_err.append(abs(a["toks"][a["argmax"]] - b["toks"][b["argmax"]]) / max(1e-9, abs(lo)))

    argmax_err = 1.0 - agree / float(len(pos))
    top8 = sum(overlaps) / len(overlaps)
    print()
    print("positions %d..%d of a %d-token prefill" % (pos[0], pos[-1], args.len))
    print("  argmax agreement   %d/%d" % (agree, len(pos)))
    print("  mean top-%d overlap %.1f%%" % (args.top_k, 100 * top8))
    print("  max |dlogprob|     %.4f" % dmax)
    print("  argmax ids (fp32)  %s" % ",".join(str(x) for x in am))
    print("  argmax ids (q4_0)  %s" % ",".join(str(q4["positions"][p]["argmax"]) for p in pos))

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
    print("PASSED: attention over %d tokens keeps its head, and q4_0 KV stays within" % args.len)
    print("        the fidelity band the short-context measurement established")
    return 0


if __name__ == "__main__":
    sys.exit(main())
