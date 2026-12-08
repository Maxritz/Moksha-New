# The RAM budget, measured under a cap

`tests/golden/bench_baseline.json` gates peak RSS against `rss_budget_mb`
(10967 MiB), and every one of those numbers was taken on a box with 96 GiB free.
That answers "how much does it touch" but not "what happens on the 16 GB laptop
the README targets". `tools/memcap_run` (Windows) closes that gap by running the
bench inside a Job Object and reporting commit, working set and page faults.

Every gated run goes through it: `bench_check` wraps the bench even when it
imposes no cap, so peak commit and page faults are recorded per entry and drift
is gated -- `commit_mb` against the recorded value, `commit` against the declared
`commit_budget_mb` (8192, the 8 GB case), and `faults/tok` because a memory-layout
regression moves faults while RSS stands still. The numbers below are the
narrative these rows came from, not the only place they live.

```
python tools/bench_check.py --bench build-cmake/moksha_bench.exe            # short
python tools/bench_check.py --bench build-cmake/moksha_bench.exe --profile pressured
```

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

## Result 3: pressure costs ~68% throughput, and no correctness

`--trim-ms 100 --trims 40` discards the child's working set 40 times over the
run, so the mapped weights cannot stay resident -- the 16 GB box that has to keep
paging the model in. These are the rows the gate compares (`--profile pressured`):

| case | decode, resident | decode, trimmed | faults/token | commit |
|---|---|---|---|---|
| q4_0 KV, ctx 32768 | 4.65 tok/s | **1.52 tok/s** (-67%) | 128k -> **1.09 M** | 1340.7 MB both |
| fp32 KV, ctx 32768 | 4.59 tok/s | **1.48 tok/s** (-68%) | 128k -> **1.10 M** | 8394.5 MB both |

The fingerprint is the interesting half: at matched step counts the logits are
identical with and without eviction (`45f3b8861d5ff791` for q4_0, `339219355c68
4f47` for fp32, measured at 8 steps). Pressure costs time, not correctness. Note
the cost is per token of decode -- 658 ms/token for q4_0 -- so this is not a
regime where the laptop remains usable, it is one where it does not crash.

Faults per token is the gateable form (total faults scale with run length, the
rate does not). At 128 steps with a fixed 40 trims it repeats to within 9% across
four runs (two reps in each of two gates) -- -9.06%, -7.04%, +4.27%,
+0.70% against the recording -- which is why it is gated at 12%. The fixed trim count
is what bought that: with time-based trimming the count varied run to run and the
rate swung 18-25%.

## What this does not prove

- `EmptyWorkingSet` is capped at 40 calls per run (`--trims`): each takes ~1-3 s
  to walk a multi-GB working set, so this is 40 cold flushes, not a sustained
  squeeze. The ~68% is a floor on the cost, not a steady-state figure.
- On a 96 GiB box the trimmed pages land on the standby list and come back as
  soft faults. A real 16 GB machine re-reads some of them from NVMe, which is
  slower. Purging standby needs administrator rights (`EmptyStandbyList`).
- A true working-set *cap* (`JOB_OBJECT_LIMIT_WORKINGSET`) needs
  `SE_INC_WORKING_SET_NAME`, also administrator, hence the trimming approach.
- Windows has no unprivileged cgroup equivalent; on Linux the same experiment is
  `systemd-run --scope -p MemoryMax=11.5G -p MemoryHigh=...`, which would also
  give real reclaim pressure rather than fault-back-from-standby.

## What the gates say now

`rss_budget_mb` (10967) stays the resident claim, and it is compared against peak
RSS from the bench, which is the right quantity: it counts mapped weights
resident. The measurements above add two rows per entry:

- **`commit_mb`** -- measured peak commit, gated as a ceiling against the
  recording (±2%) and against **`commit_budget_mb` (8192)**. Commit is what a
  smaller-memory machine actually dies on: below the demand the arena reservation
  fails at load with `cannot reserve engine arena`, not mid-job. Every supported
  entry sits at 395 MB (1B class) to 1.3 GB (7B q4_0 32K), so the 8 GB claim has
  ~6.9 GB of headroom; the one entry that exceeds it is the fp32 32K eviction
  probe (`gigabatem-7b-q8_0-32k-trim`, ~8.2 GB of arena), which is deliberately
  the configuration that does *not* fit and carries `commit_budget_mb: null`.
- **`faults/tok`** -- page faults per token, gated as a ceiling (±12%). Resident
  runs land at ~1.3k faults/token (1B) and this is the row that catches a layout
  regression: a new temporary, a bad copy or a moved buffer shows up as faults
  even when RSS and commit are unchanged.

Both are measured, not modelled: they come from the Job Object's
`PeakProcessMemoryUsed`/`PagefileUsage` and `PROCESS_MEMORY_COUNTERS_EX`, so a
green gate means the box really did commit that much.

What is still *not* gated: nothing under `--trim-ms`. A trimmed run's `rss_mb`,
`peak_rss_mb` and the budget are printed as `n/a (trimmed)` because the resident
set there is whatever survived the last `EmptyWorkingSet`, i.e. a property of the
flush cadence rather than of the engine. Decode throughput and `faults/tok` are
gated, since those are the quantities a pressured run is for.
