# A model-free drafter for `--spec`: candidate note

**Status:** candidate. No code was written for it. The idea comes from the
moksha drafter spec (suffix and trie lookup over the committed text); that file is
not in this repo, so this note follows its core idea and names the places where
its own numbers would have to fill in.

**Question.** `--spec` is exact and slower: 0.82x and 0.77x on the two prompts
recorded in [SPEC_DECODE_PLAN](SPEC_DECODE_PLAN.md), because a draft block costs
~49 ms against a 188 ms target forward. A drafter with no weights and no forward
costs almost nothing. Is that enough to matter, and what must hold on a hybrid
target before it can ship?

## 1. What the drafter is

It proposes tokens by looking at the text that already exists, and nothing else:

1. Keep the committed token ids of the request (prompt plus emitted) in a ring.
2. Index them: every position whose last `k` ids match, keyed by a hash of those
   `k` ids.
3. At a round, take the last `k` committed ids, find the most recent match, and
   propose the `B` ids that followed it. No match means no proposal.

There is no model, no forward pass, no tap capture, and no vocabulary of its own.
Whatever it proposes is only a candidate: the target verifies it (section 3).

## 2. Where it plugs into the existing path

The seam already exists. `tools/moksha_cli.cpp` asks the engine for candidates and
then verifies them one by one:

| today | with a model-free drafter |
| --- | --- |
| `e.draft_propose(last, cand)` -> `Dflash::propose` | same call, filled from the suffix index |
| `Dflash::push(taps)` from the target forward | not needed: the ids are the input |
| `Dflash::share(embd, head, gemm, pool)` | not needed: no weights |
| `--drafter PATH` loads a GGUF and checks width/vocab | a new `--suffix-draft` flag, no file |

So the work is a second implementation behind `Engine::draft_propose`, not a
change to the verify loop. The loop already handles a round with no proposals
(`ncand == 0` counts no block and no proposal), so a cold index degrades to plain
decode exactly.

The taps matter for cost as well: the current path copies 36 KB/token of residual
rows and pushes them into the drafter on every forward. The suffix drafter removes
that from the hot path.

## 3. What it can and cannot buy

From [SPEC_DECODE_PLAN](SPEC_DECODE_PLAN.md) section 1, sequential verification is
capped at 1.0x whatever the drafter does, because every committed token still pays
one full forward. Today's loss is the draft term:

```
ms/token = T_target + draft / (1 + a)      # 188 + 49 / 3.52 = 202 ms
```

A free drafter removes the second term, so the expected result is about 1.0x, not
a speedup. That is still a real gain against today's 0.82x, and it is the
cheapest way to find out how much the drafter itself costs.

It cannot fix gate G1 (rows per token). Only higher acceptance can, and that is
where a suffix drafter earns its keep: on copy-heavy work (editing, quoting,
repeating a file) the next tokens often appear verbatim earlier in the context,
and that is the case a trained 3-layer drafter is worst at.

## 4. Exactness gates, with the qwen35 hybrid state

`qwen35` is the hard case. Its hybrid layers keep a sliding window of raw keys
plus a recurrent state: `conv_state_` (n_layer x (d_conv-1) x conv_dim) and
`ssm_state_` (n_layer x nv x hd x hd), both f32 and both updated in place. `Engine::eval()`
advances `pos_` monotonically and there is no rewind. Today that is safe only
because every committed token is one `eval()` call.

Any implementation must pass all of these:

| gate | what it checks | pass condition |
| --- | --- | --- |
| S1 ids | `test_spec_identity` with the suffix drafter attached | emitted ids equal plain greedy, byte for byte |
| S2 state | `ssm_state_`, `conv_state_`, the window ring and `pos_` after 64 tokens | equal to a plain-decode run, byte for byte |
| S3 miss | a round whose first proposal is rejected | the same four buffers are unchanged |
| S4 no batching on hybrid | a batched verify pass may not run on qwen35 | snapshots of all four buffers exist and S2/S3 pass with them |
| S5 acceptance | `[spec blocks]` and `[spec slots]` | rows per token <= 1.6 before any batched pass (plan gate G1) |

S2 is the gate that a hybrid target needs and the KV-only path does not: the
recurrent state is order-sensitive f32 accumulation, so a batched commit that
rounds differently would move it silently. S4 says the current design must not be
widened until a snapshot and restore exists for those two buffers; the plan's
section 2 batched pass is exactly the change that would need it.

## 5. Cost and risk

- Memory: the index over the committed ids. It is bounded by the context, and it
  is bytes per token, not model bytes. Take the exact structure and `k` from the
  spec.
- Risk to output: none that S1 cannot catch, because the target still decides
  every token. The only silent risk is the hybrid state, which S2 and S3 cover.
- Risk to speed: a round that proposes nothing costs one hash lookup and then
  plain decode, so the floor is plain decode, not a loss.

## 6. Nearest experiment

Behind `--suffix-draft`, on the same three prompts the plan uses (two code, one
prose): run `--suffix-draft --spec`, then read `[spec blocks]`, `[spec slots]`,
rows per token and ms/token, and diff the ids against plain greedy. Kill the idea
if rows per token stays above 1.6 on all three, or if no prompt beats plain
decode.

## Verdict

Worth one experiment. It is small, it needs no new weights, it cannot change the
output if S1 to S3 hold, and it attacks the one term the current drafter pays on
every forward. It is not a fix for the verification arithmetic: that still needs
acceptance, and on a qwen35 target it also needs a state snapshot before anything
batched may run.
