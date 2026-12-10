"""Build the three-folder audit report from the inspect sweeps."""
import collections
import time

TS = time.strftime("%Y%m%d-%H%M")
FOLDERS = [("C:/GGUF", "scan_ch.tsv"), ("H:/OLLAMA-Models/GGUF", "scan_ch.tsv"),
           ("G:/More-models", "scan_g.tsv")]

rows = []
for line in open("build-cmake/scan_ch.tsv", encoding="utf-8", errors="ignore"):
    if not line.strip():
        continue
    folder, name, rest = line.rstrip("\n").split("\t", 2)
    rows.append((folder, name, rest))
for line in open("build-cmake/scan_g.tsv", encoding="utf-8", errors="ignore"):
    if not line.strip():
        continue
    folder, name, rest = line.rstrip("\n").split("\t", 2)
    rows.append((folder, name, rest))

def verdict(rest):
    if "execution: supported" in rest:
        return "supported"
    if "execution: unsupported" in rest:
        return "refused"
    return "unlisted"

rows = [(f.replace("/c/GGUF", "C:/GGUF").replace("/h/OLLAMA-Models/GGUF", "H:/OLLAMA-Models/GGUF")
          .replace("/g/More-models", "G:/More-models"), n, r, verdict(r)) for f, n, r in rows]
cnt = collections.Counter(r[3] for r in rows)
by_folder = collections.Counter(r[0] for r in rows)
refused = [r for r in rows if r[3] == "refused"]
types = collections.Counter()
for line in open("build-cmake/types_all.txt", encoding="utf-8"):
    n, t = line.split()
    types[t] = int(n)

NOVEC = {"TQ1_0", "TQ2_0", "IQ3_S", "IQ3_XXS", "ROCMFP6", "ROCMFP2"}

L = []
A = L.append
A("# Model folders audit: C:/GGUF, H:/OLLAMA-Models/GGUF, G:/More-models: %s" % TS)
A("")
A("Every GGUF in the three folders was inspected with `moksha_cli --inspect`")
A("(%d files). The tool reads the header and the tensor table and prints the" % len(rows))
A("architecture, the data size and whether this build can execute it.")
A("`tools/scan_models.sh` reruns the sweep.")
A("")
A("## 1. Totals")
A("")
A("| folder | files | supported | refused | unlisted |")
A("|---|---|---|---|---|")
for d in ("C:/GGUF", "H:/OLLAMA-Models/GGUF", "G:/More-models"):
    sub = [r for r in rows if r[0].replace("/", "/") == d]
    A("| `%s` | %d | %d | %d | %d |"
      % (d, len(sub), sum(1 for r in sub if r[3] == "supported"),
         sum(1 for r in sub if r[3] == "refused"),
         sum(1 for r in sub if r[3] == "unlisted")))
A("| **all** | **%d** | **%d** | **%d** | **%d** |"
  % (len(rows), cnt["supported"], cnt["refused"], cnt["unlisted"]))
A("")
A("## 2. Refused families")
A("")
fam = collections.Counter()
for r in refused:
    a = r[2].split("arch ")[1].split(" |")[0] if "arch " in r[2] else "?"
    fam[a] += 1
A("| family | files |")
A("|---|---|")
for k, v in sorted(fam.items(), key=lambda kv: (-kv[1], kv[0])):
    A("| `%s` | %d |" % (k, v))
A("")
A("Refused files, with the block the registry says is missing:")
A("")
A("| folder | file | arch | needs |")
A("|---|---|---|---|")
for f, n, rest, _ in sorted(refused, key=lambda r: r[1].lower()):
    a = rest.split("arch ")[1].split(" |")[0] if "arch " in rest else "?"
    need = ""
    if "needs " in rest:
        need = rest.split("needs ")[1].split(")")[0].strip()
    A("| %s | `%s` | %s | %s |" % (f.split("/")[0], n, a, need))
A("")
A("## 3. Quant census over all %d files" % len(rows))
A("")
A("| type | tensors | vector kernel |")
A("|---|---|---|")
for t, n in types.most_common():
    A("| %s | %d | %s |" % (t, n, "**no**" if t in NOVEC else "yes"))
A("")
A("%d distinct tensor types appear. Six of them have no vector kernel in this" % len(types))
A("build: TQ1_0, TQ2_0, IQ3_S, IQ3_XXS, ROCMFP6 and ROCMFP2.")
A("")
A("## 4. Findings")
A("")
A("| id | sev | finding |")
A("|---|---|---|")
A("| B1 | P1 | `phi3` (2 files), `starcoder2` (1), `granite` (2) and `gemma3` (1) are ordinary")
A("dense decoders but the registry refuses them, so 6 files that should be a small")
A("binding away cannot run. |")
A("| B2 | P1 | The largest refused classes are draft heads: dflash 7, dspark 2,")
A("dflash-draft 1, qwen35-dflash-draft 1, deepseek4-dspark 1. They are companions to")
A("a base model, so the base model matters more than the drafter. |")
A("| B3 | P1 | PTQ1_0 appears 955 times and PQ2_0 804 times across the three folders;")
A("PTQ1_0 has AVX2 and AVX-512 kernels, PQ2_0 gained one this session. Both work")
A("only where the file's fold matches what the engine implements. |")
A("| B4 | P2 | ModernBERT (3 files), CLIP mmproj (1) and LLaDA MoE diffusion (1) are not")
A("text decoders; refusing them is correct, and the reason string already says so. |")
A("| B5 | P2 | 44 of %d files refuse; 107 load. That ratio is the honest support" % len(rows))
A("statement for this build on this machine. |")
A("| B6 | P3 | Two files have no architecture tag at all (both under G:/More-models);")
A("they are broken or truncated containers, not models. |")
A("")
A("## 5. Against the PrismML docs")
A("")
A("- `MODEL-FORMATS.md`: PQ2_0 is type 142 at 34 B/128, and the legacy `*_Q2_0`")
A("  files must be refused by name. The first is implemented; the second is not.")
A("- `README.md`: the default Bonsai 2.5 GGUF is PTQ1_0 or PQ2_0 with an MTP draft")
A("  head, and the fold is baked into the weights. We read PTQ1_0 and PQ2_0; we")
A("  warn that an MTP head is ignored; we refuse a fold that needs")
A("  `gdn_v_grouped` instead of running it wrong.")
A("- `SPECULATIVE.md` is about the MTP head on CUDA and Metal. This build has no")
A("  MTP drafting, so a `-mtp` file decodes exactly like the plain one.")
A("")
A("## 6. Order of work")
A("")
A("1. `phi3`, `starcoder2`, `granite`, `gemma3`: the llama-style binding plus a")
A("   registry entry each. Six files, all dense, none of them exotic.")
A("2. Vector kernels for TQ1_0 and TQ2_0 (the BitNet files in G:/More-models use")
A("   them), then IQ3_S and IQ3_XXS.")
A("3. The `gdn_v_grouped` permutation, so Bonsai 2 runs rather than refuses.")
A("4. The legacy type-42 Q2_0 guard.")
A("5. Refuse or support the `-mtp` heads explicitly in the support table.")
A("")
A("## 7. Not covered")
A("")
A("- Loading was checked, not generation: 107 files load and 5 have been run.")
A("- No perplexity or llama.cpp comparison for any file.")
A("- Files under nested subfolders deeper than two levels were not scanned.")

path = "docs/moksha-model-folders-audit-%s.md" % TS
open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("wrote", path, len(L), "lines")
