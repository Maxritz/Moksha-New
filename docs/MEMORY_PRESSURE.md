# The RAM budget, measured under a cap

`tests/golden/bench_baseline.json` gates peak RSS against `rss_budget_mb`
(10967 MiB), and every one of those numbers was taken on a box with 96 GiB free.
That answers "how much does it touch" but not "what happens on the 16 GB laptop
the README targets". `tools/memcap_run` (Windows) closes that gap by running the
bench inside a Job Object and reporting commit, working set and page faults.

```
memcap_run [--commit-mb N] [--trim-ms N] -- build-cmake/moksha_bench.exe --model ... --ctx ... --kvq4
```

## Result 1: at the README's budget, a *commit* cap never binds

| case (gigabatem-7b q8_0, 16 threads) | commit demand | peak RSS | decode | page faults |
|---|---|---|---|---|
| q4_0 KV, ctx 4096 (the default entry) | **329 MB** | 7362 MB | 4.65 tok/s | 1.92 M |
| fp32 KV, ctx 4096 | **1211 MB** | 8242 MB | 4.54 tok/s | 2.14 M |
| q4_0 KV, ctx 32768 | **1341 MB** | 8371 MB | 4.58 tok/s | 2.17 M |
| fp32 KV, ctx 32768 | **8394 MB** | 15411 MB | 4.59 tok/s | 3.98 M |

Everything fits 11.5 GB of commit with room to spare, including the fp32 32K run
that the RSS gate rejects. The cap is not what the budget constrains: read-only
mapped GGUF pages are file-backed, so 7.7 GB of the footprint is page cache,
which no commit limit sees. **The 11.5 GB claim is about resident memory, and a
commit cap cannot falsify it — nor confirm it.**

## Result 2: the failure point is exact, and it is clean

The arena is reserved once at load, so a commit cap below the demand fails
immediately with an error rather than a crash or a slow death:

| case | passes at | fails at | demand |
|---|---|---|---|
| q4_0 KV, ctx 32768 | 1350 MB | 1300 MB | 1340.7 MB |
| fp32 KV, ctx 32768 | 8400 MB | 8000 MB | 8394.4 MB |

```
load failed: engine: cannot reserve engine arena
memcap: exit=1 elapsed_s=0.01
```

## Result 3: pressure costs 59–69% throughput, and no correctness

`--trim-ms 100` discards the child's working set for the life of the run, so the
mapped weights cannot stay resident — the 16 GB box that has to keep paging the
model in. Same entries, same fingerprints:

| case | decode, resident | decode, trimmed | faults | fingerprint |
|---|---|---|---|---|
| q4_0 KV, ctx 32768 | 4.58 tok/s | **1.42 tok/s** (−69%) | 2.17 M → **11.57 M** | `45f3b8861d5ff791` both |
| fp32 KV, ctx 32768 | 4.59 tok/s | **1.88 tok/s** (−59%) | 3.98 M → **9.96 M** | `339219355c684f47` both |

The fingerprint equality is the interesting half: logits are bit-identical when
every weight page is evicted and re-faulted between tokens. Pressure costs time,
not correctness. Note the cost is per token of decode — 703 ms/token for q4_0 —
so this is not a regime where the laptop remains usable, it is one where it does
not crash.

## What this does not prove

- `EmptyWorkingSet` fired only 3–4 times per run: it takes ~1–2 s to walk a
  multi-GB working set, so this is a handful of cold flushes, not a sustained
  squeeze. The 59–69% is a floor on the cost, not a steady-state figure.
- On a 96 GiB box the trimmed pages land on the standby list and come back as
  soft faults. A real 16 GB machine re-reads some of them from NVMe, which is
  slower. Purging standby needs administrator rights (`EmptyStandbyList`).
- A true working-set *cap* (`JOB_OBJECT_LIMIT_WORKINGSET`) needs
  `SE_INC_WORKING_SET_NAME`, also administrator, hence the trimming approach.
- Windows has no unprivileged cgroup equivalent; on Linux the same experiment is
  `systemd-run --scope -p MemoryMax=11.5G -p MemoryHigh=...`, which would also
  give real reclaim pressure rather than fault-back-from-standby.

## What the budget gate should say

`rss_budget_mb` is currently compared against peak RSS from the bench, which is
the right quantity for this claim (it counts mapped weights resident). What the
measurements above add is the *reason* it is right and a second number worth
recording: commit demand, which is what a smaller-memory machine actually fails
on. Recorded per entry it would let a machine with 8 GB of usable RAM know what
fits before running into `cannot reserve engine arena` mid-job.
