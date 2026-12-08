#!/usr/bin/env python3
"""Produce a reference logit dump from llama.cpp for tests/test_logits_ref.cpp.

Uses llama-server's native /completion endpoint with n_probs, which returns the
top-K logprobs for the next-token distribution at a given prefix. That is the
stable, documented way to get per-position distributions out of llama.cpp; the
binary logit dumps (llama-perplexity --save-all-logits) are whole-perplexity
runs in an undocumented layout and are wildly oversized for a handful of
positions.

Token ids are passed explicitly (as an integer array prompt) so the tokenizer
never enters the comparison -- the same ids go to both engines.

Usage:
  python tools/ref_logits.py --llama-bin <dir with llama-server.exe> \
      --model <model.gguf> --ids 128000,791,6864,315 --out tests/golden/x.logits

Then:
  MOKSHA_LOGITS_MODEL=<model.gguf> ./build-cmake/test_logits_ref.exe tests/golden/x.logits

Standard library only (urllib), so it runs anywhere a GGUF and llama-server do.
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


# GGUF header value types -> fixed byte width (strings and arrays handled apart).
_GGUF_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _gguf_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _gguf_skip(f, t):
    if t == 8:
        _gguf_str(f)
    elif t == 9:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if etype in _GGUF_FIXED:
            f.seek(count * _GGUF_FIXED[etype], 1)
        else:
            for _ in range(count):
                _gguf_skip(f, etype)
    elif t in _GGUF_FIXED:
        f.seek(_GGUF_FIXED[t], 1)
    else:
        raise ValueError(f"unknown gguf value type {t}")


def gguf_vocab(path):
    """Row count of tokenizer.ggml.tokens, read from the GGUF header.

    Taken from the file rather than from llama-server's response: the server
    reports n_vocab on /props, not on /completion, so relying on the response
    silently wrote 'n_vocab 0' and disabled the vocabulary check downstream.
    """
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"not a gguf file: {path}")
        (version,) = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"unsupported gguf version {version}")
        _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        for _ in range(n_kv):
            key = _gguf_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            if key == "tokenizer.ggml.tokens" and t == 9:
                (etype,) = struct.unpack("<I", f.read(4))
                (count,) = struct.unpack("<Q", f.read(8))
                if etype != 8:
                    raise ValueError(f"tokenizer.ggml.tokens has element type {etype}")
                return count
            _gguf_skip(f, t)
    raise ValueError("tokenizer.ggml.tokens missing from gguf header")


def parse_ids(text):
    ids = [int(tok) for tok in text.replace(" ", ",").split(",") if tok.strip()]
    if len(ids) < 2:
        sys.exit("error: --ids needs at least 2 token ids")
    return ids


def post_json(url, payload, timeout=600):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(base, proc, timeout=600):
    """Poll /health until the server answers, failing fast if it dies."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"error: llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    sys.exit("error: llama-server did not become ready in time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-bin", required=True, help="directory containing llama-server.exe")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True, help="comma-separated token ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--ref-tag", default=None, help="label written to the ref line")
    args = ap.parse_args()

    ids = parse_ids(args.ids)
    server = os.path.join(args.llama_bin, "llama-server.exe")
    if not os.path.isfile(server):
        sys.exit(f"error: not found: {server}")
    if not os.path.isfile(args.model):
        sys.exit(f"error: model not found: {args.model}")

    # The vocabulary size goes into the dump so the consumer can refuse a golden
    # made against a different model; a zero there disables that check silently.
    n_vocab = gguf_vocab(args.model)
    if n_vocab <= 0:
        sys.exit("error: could not determine n_vocab from the gguf header")

    # llama.cpp reports its own version when asked; record it so a golden file
    # can be traced to the exact oracle that produced it.
    ref_tag = args.ref_tag
    if not ref_tag:
        try:
            ver = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=120)
            blob = (ver.stdout or "") + (ver.stderr or "")
            line = next((l.strip() for l in blob.splitlines() if "version:" in l), "llama.cpp")
            ref_tag = line.replace("version:", "").strip()
        except (OSError, subprocess.SubprocessError):
            ref_tag = "llama.cpp"

    log_path = os.path.join(tempfile.gettempdir(), "llama-server-ref.logits.log")
    log = open(log_path, "w")
    cmd = [
        server,
        "-m", args.model,
        "-c", str(args.ctx),
        "-t", str(args.threads),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-ngl", "0",
    ]
    proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    base = f"http://127.0.0.1:{args.port}"
    try:
        wait_ready(base, proc)

        lines = ["# moksha logits differential v1", f"ref {ref_tag}"]
        lines.append(f"model_name {os.path.basename(args.model)}")
        lines.append(f"model_bytes {os.path.getsize(args.model)}")
        lines.append(f"n_vocab {n_vocab}")
        lines.append(f"ctx {args.ctx}")
        lines.append(f"topk {args.top_k}")
        lines.append("prompt_ids " + " ".join(str(i) for i in ids))

        for pos in range(len(ids)):
            # Prompt of pos+1 tokens -> distribution after those tokens, which
            # is the distribution Moksha reports for position `pos`.
            # Every sampler knob is neutralised. llama-server applies
            # repeat/presence penalties to the distribution it REPORTS, and
            # those grow with how often a token already appeared in the
            # prompt -- which fakes a "diverging" engine at deeper positions.
            payload = {
                "prompt": ids[: pos + 1],
                "n_predict": 1,
                "n_probs": args.top_k,
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "min_p": 0.0,
                "typical_p": 1.0,
                "repeat_penalty": 1.0,
                "repeat_last_n": 0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "cache_prompt": False,
                "add_special": False,
                "stream": False,
            }
            resp = post_json(base + "/completion", payload)
            cps = resp.get("completion_probabilities")
            if not cps:
                sys.exit(f"error: no completion_probabilities at pos {pos}: {json.dumps(resp)[:400]}")
            top = cps[0].get("top_logprobs") or []
            if not top:
                sys.exit(f"error: empty top_logprobs at pos {pos}")
            top = sorted(top, key=lambda t: t["logprob"], reverse=True)[: args.top_k]
            lines.append(f"pos {pos} argmax {top[0]['id']}")
            for t in top:
                lines.append(f"tok {t['id']} {t['logprob']:.6f}")
            # Cross-check the header value against whatever the server states,
            # so a golden is never written for the wrong artifact.
            server_vocab = int(resp.get("n_vocab") or 0)
            if server_vocab and server_vocab != n_vocab:
                sys.exit(f"error: n_vocab mismatch at pos {pos}: gguf {n_vocab}, server {server_vocab}")

        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {len(ids)} positions x {args.top_k} logits from llama.cpp -> {args.out}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


if __name__ == "__main__":
    main()
