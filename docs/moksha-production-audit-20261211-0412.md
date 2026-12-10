# Production audit: MOKSHA 20261211-0412

Production audit: 61/100, risky. The engine loads 107 of 153 local files and
refuses the rest by name, but one family accepts a file and answers with
garbage only when its guard is absent, and six local files load without ever
being run end to end.

## Blockers

- Any family added to the binding table without a coherence test can answer
  with fluent garbage (granite did exactly that at 9.8 tok/s before the guard
  and still does while its binding is being fixed).
- `ctest` is green (28/28) but 102 of the 107 loadable files have no generation
  run, so "loads" is not "works".

## High-value fixes

- Run one greedy prompt per loadable file and record the text; that is the only
  test that catches a wrong graph.
- Add a PQ2_0 dequant test next to `test_q1_0`.
- Implement `gdn_v_grouped`; the specification is now exact.
- Publish the measured support table (done) and keep it generated, not typed.

## Evidence checked

- `git log`, `git status`, the three audit documents, README support tables.
- `ctest --test-dir build-cmake -C Release` -> 28/28 in 137.15 s.
- Real runs: Bonsai Q1_0, Llama-3.2-1B q4_0, Llama-3.2-1B `_vk`, granite 3B,
  Phi-4 x2 (refused), starcoder2 (refused), gemma3 (refused), PQ2_0 Bonsai 2
  (refused), engram container (bad magic), ds41 shard 1 (metadata only).

## Evidence missing

- A reference binary on this machine for logit parity (llama.cpp) on the same
  files. Without it, coherence is judged by reading the text.
- Shards 6 of the DeepSeek 4.1 set.
- Perf counters.

## Next action

Implement the `gdn_v_grouped` permutation, then run one prompt per loadable
file and put the results in the ledger.
