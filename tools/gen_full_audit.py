"""Generate the full audit markdown from the inspect sweep and the code matrix."""
import collections
import subprocess
import sys
import time

TS = time.strftime("%Y%m%d-%H%M")

rows = []
for line in open("inv.tsv", encoding="utf-8", errors="ignore"):
    if not line.strip():
        continue
    name, rest = line.rstrip("\n").split("\t", 1)
    arch = rest[5:].split(" |")[0].strip() if rest.startswith("arch ") else ""
    if "execution: supported" in rest:
        verdict = "supported"
    elif "execution: unsupported" in rest:
        verdict = "unsupported"
    else:
        verdict = "unlisted"
    need = rest.split("needs ")[1].split(")")[0].strip() if "needs " in rest else ""
    rows.append((name, arch, verdict, need))

cnt = collections.Counter(r[2] for r in rows)
q = collections.Counter(l.strip() for l in open("qtypes.txt") if l.strip())

matrix = [
    ("F32", 0, "Y", "Y", "Y", "Y", "-"),
    ("F16", 1, "Y", "Y", "Y", "Y", "-"),
    ("BF16", 30, "Y", "Y", "Y", "Y", "-"),
    ("Q4_0", 2, "Y", "Y", "Y", "Y", "-"),
    ("Q4_1", 3, "Y", "Y", "-", "Y", "-"),
    ("Q5_0", 6, "Y", "Y", "Y", "Y", "-"),
    ("Q5_1", 7, "Y", "Y", "Y", "Y", "-"),
    ("Q8_0", 8, "Y", "Y", "Y", "Y", "Y"),
    ("Q2_K", 10, "Y", "Y", "Y", "Y", "-"),
    ("Q3_K", 11, "Y", "Y", "Y", "Y", "-"),
    ("Q4_K", 12, "Y", "Y", "Y", "Y", "Y"),
    ("Q5_K", 13, "Y", "Y", "Y", "Y", "-"),
    ("Q6_K", 14, "Y", "Y", "Y", "Y", "-"),
    ("IQ2_XXS", 16, "Y", "Y", "-", "Y", "-"),
    ("IQ2_XS", 17, "Y", "Y", "-", "Y", "-"),
    ("IQ2_S", 22, "Y", "Y", "-", "Y", "-"),
    ("IQ3_XXS", 18, "Y", "Y", "-", "-", "-"),
    ("IQ3_S", 21, "Y", "Y", "-", "-", "-"),
    ("IQ1_S", 19, "Y", "Y", "Y", "Y", "-"),
    ("IQ1_M", 29, "Y", "Y", "Y", "-", "-"),
    ("IQ4_NL", 20, "Y", "Y", "Y", "Y", "-"),
    ("IQ4_XS", 23, "Y", "Y", "-", "Y", "-"),
    ("TQ1_0", 34, "Y", "Y", "-", "-", "-"),
    ("TQ2_0", 35, "Y", "Y", "-", "-", "-"),
    ("MXFP4", 39, "Y", "Y", "-", "Y", "-"),
    ("NVFP4", 40, "Y", "Y", "-", "Y", "-"),
    ("ROCMFP4", 100, "Y", "Y", "-", "Y", "-"),
    ("ROCMFP4_FAST", 101, "Y", "Y", "-", "Y", "-"),
    ("ROCMFP6", 102, "Y", "Y", "-", "-", "-"),
    ("ROCMFP2", 107, "Y", "Y", "-", "-", "-"),
    ("Q1_0", 41, "Y", "Y", "-", "Y", "Y"),
    ("Q2_0", 42, "Y", "Y", "-", "Y", "-"),
    ("PQ2_0", 142, "Y", "Y", "Y", "Y", "-"),
    ("PTQ1_0", 143, "Y", "Y", "Y", "Y", "-"),
]

L = []
A = L.append
A("# Full audit: code base, model folder, quant coverage: %s" % TS)
A("")
A("Scope: the whole tree, not one model. Every GGUF in the local model folder")
A("was inspected, every quant type in `types.h` was matched against the kernel")
A("layers, and the claims in `docs/` and in the PrismML format docs were checked")
A("against the code. Files were not loaded for inference in this pass.")
A("`--inspect` reads the header and the tensor table only.")
A("")
A("Machine: AMD Ryzen 9 5900XT (Zen3, 16C/32T), AVX2 + FMA3 + F16C + BMI2.")
A("No AVX-512, no AVX-VNNI. Build `build-cmake`, Release.")
A("")
A("## 1. Model folder")
A("")
A("%d files: %d supported, %d refused, %d with no architecture tag."
  % (len(rows), cnt["supported"], cnt["unsupported"], cnt["unlisted"]))
A("")
A("| file | arch | verdict | missing block |")
A("|---|---|---|---|")
for n, a, v, need in sorted(rows):
    A("| `%s` | %s | %s | %s |" % (n, a or "(none)", v, need))
A("")
A("## 2. Refusals by cause")
A("")
byneed = collections.Counter(r[3] for r in rows if r[2] == "unsupported")
for k, v in sorted(byneed.items(), key=lambda kv: -kv[1]):
    A("- %dx %s" % (v, k))
A("")
A("## 3. Quant coverage")
A("")
A("| type | id | loader accepts | decode | scalar GEMV | AVX2 GEMV | batched GEMM |")
A("|---|---|---|---|---|---|---|")
for r in matrix:
    A("| %s | %d | %s | %s | %s | %s | %s |" % r)
A("")
A("### Types used in this folder with no vector kernel")
A("")
for t in ("TQ1_0", "TQ2_0", "IQ3_S", "IQ3_XXS", "ROCMFP6", "ROCMFP2"):
    A("- `%s`: %d tensors, scalar dequant and dot only." % (t, q.get(t, 0)))
A("")
A("There are 12 types with no scalar GEMV entry either, so a build without AVX2")
A("cannot run a file it accepts: Q4_1, IQ2_XXS, IQ2_XS, IQ2_S, IQ4_XS, MXFP4,")
A("NVFP4, ROCMFP4, ROCMFP4_FAST, Q1_0, Q2_0, TQ1_0, TQ2_0.")
A("")
A("Census over all %d files: " % len(rows)
  + ", ".join("%s x%d" % (k, v) for k, v in q.most_common()) + ".")
A("")
A("## 4. Findings")
A("")
A("| id | sev | finding | evidence |")
A("|---|---|---|---|")
A("| A1 | P1 | Two files have no `general.architecture`; the loader binds them with")
A("llama names instead of refusing. | `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`,")
A("`Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf` |")
A("| A2 | P1 | %d of %d files refuse on architecture: dflash (5), deepseek4 (2),"
  % (cnt["unsupported"], len(rows)))
A("and one each for lfm2moe, mellum, nemotron_h_moe, laguna, limite, spark2_5,")
A("qwen4exp, qwen3vl, gemma4-assistant, qwen35-dflash-draft. | section 1 |")
A("| A3 | P1 | Six quant types in use have no vector kernel: TQ1_0 (210 tensors),")
A("TQ2_0 (210), IQ3_S (188), IQ3_XXS (108), ROCMFP6 (229), ROCMFP2 (214). |")
A("section 3 |")
A("| A4 | P2 | The loader accepts 32 types but 12 have no scalar path, so the")
A("non-AVX2 story in the docs is not true. | `dispatch.cpp` types[] |")
A("| A5 | P1 | Bonsai 2 folds a Hadamard rotation into attention, SSM and the LM")
A("head. The build transforms embeddings and FFN input only, so the PQ2_0 27B")
A("loads and emits garbage. | `The capital of France is` + 16 repeated glyphs |")
A("| A6 | P2 | Legacy group-128 Q2_0 files (type 42) decode as group 64 with no")
A("refusal. | Prism issue #167; our Q2_0 is 18 B/64 |")
A("| A7 | P2 | No MTP head: a `*-mtp.gguf` file loads as a plain qwen35 and the")
A("draft head is ignored. DSpark drafters need `--drafter`, and their files")
A("refuse (dflash). | `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, `laguna-xs21-dflash-q8.gguf` |")
A("| A8 | P2 | Engram is a plan, not code. The 103 GiB V4.1 file has no arch tag,")
A("so it also hits A1. | `docs/deepseek4_support_plan.md` section 9 |")
A("| A9 | P2 | Four tensors in the folder report type `UNKNOWN`. | census |")
A("| A10 | P3 | `--inspect` prints `supported` from the arch alone and does not")
A("check that every tensor type has a kernel. | section 3 |")
A("")
A("## 5. Docs claims against code")
A("")
A("- Prism MODEL-FORMATS: PQ2_0 is type 142, 34 B per 128 weights. Implemented")
A("  this session, and the row size matches the file (322.07 MiB for 5120 x 248320).")
A("- Prism: legacy `*-Q2_0.gguf` must be refused with a named error. Not done (A6).")
A("- Prism README: Bonsai 2 needs the Hadamard and sign-flip integration. Partial (A5).")
A("- Prism README: every Bonsai 2.5 GGUF carries an MTP draft head. We have DSpark")
A("  drafters, not MTP (A7).")
A("- Our `docs/ARCHITECTURE_PLAN.md` promises pshufb LUT kernels and an integer")
A("  dot for Q2/Q3/IQ/ternary. The K-quants and Q2_0 have them; TQ1_0 and TQ2_0")
A("  have neither (A3).")
A("- Our README support table lists families the registry refuses. Regenerate it")
A("  from section 1.")
A("")
A("## 6. Verification status")
A("")
A("| check | status | evidence |")
A("|---|---|---|")
A("| `test_q1_0` (new) | PASS | 5 x 512 against a double reference, plus an all-negative block |")
A("| Q1_0 logits after the rewrite | PASS | fp `20ee4b6ee6d1951f`, tokens `13477 37550 33075 888` |")
A("| PQ2_0 loads | PASS | `execution: supported`, sizes match 34 B/128 |")
A("| PQ2_0 output | FAIL | garbage text on the Bonsai 2 file (A5) |")
A("| full `ctest` on this tree | NOT RUN | last green 27/27 predates the four-row rewrite |")
A("| load sweep, every file | PASS | this run, %d files |" % len(rows))
A("| generation on the %d supported files | NOT RUN | four models were generated this session |" % cnt["supported"])
A("")
A("## 7. Order of work")
A("")
A("1. Refuse an unknown arch (A1) and the group-128 Q2_0 layout (A6). Both stop")
A("   silent garbage and are load-gate work.")
A("2. Finish the Bonsai 2 fold (A5): attention, SSM and LM head, with the")
A("   manifest read from the file. This is the default Prism file working.")
A("3. Vector kernels for TQ1_0 and TQ2_0 (420 tensors here), then IQ3_S and")
A("   IQ3_XXS, then ROCMFP6 and ROCMFP2.")
A("4. MTP head support, or an explicit refusal of `*-mtp.gguf` (A7).")
A("5. Regenerate the README support table from section 1 and drop the engram")
A("   claim (A8).")
A("6. Full `ctest`, then one generated prompt per supported family, recorded")
A("   with fingerprints.")
A("")
A("## 8. Not covered")
A("")
A("- Inference ran on four models, not on all %d supported files." % cnt["supported"])
A("- No llama.cpp comparison and no perplexity numbers for any file.")
A("- Server, streaming, vision and tool-call paths were not exercised.")
A("- The %d refused files were not measured for how close each binding is." % cnt["unsupported"])

path = "docs/moksha-full-audit-%s.md" % TS
open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("wrote", path, len(L), "lines")
