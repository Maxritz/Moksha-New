# A faster speculative decode: the break-even arithmetic, and the gates

**Status:** design note. No code was written for it. Every number below is taken
from a run recorded in [README](../README.md#speculative-decoding-dspark-drafter)
or `docs/AUDIT_AND_ROADMAP.md`; none is a projection unless it says "estimate".

**Question.** `--spec` emits exactly the tokens plain greedy emits, and it is
slower: 0.82x on a code prompt and 0.77x on a prose prompt (4.37 and 3.99 tok/s
against 5.2-5.3). What would have to be true for it to be faster, and what is the
cheapest experiment that can falsify the idea before anyone builds it?

---

## 1. What the loop does now

`speculate()` in `tools/moksha_cli.cpp:403-500` runs one round per draft block:

```
next = argmax(logits)              # from the previous forward
cand = drafter.propose(last)       # 7 proposals, one block, ~49 ms
for i in 0..6:
    if cand[i] != next: break      # first miss ends the round
    commit(next)                   # one full target forward, ~188 ms
    next = argmax(logits)
commit(next)                       # one more full target forward
```

Each `commit()` is `Engine::eval()`, i.e. one whole target forward. Every forward
completes exactly one token. So for `a` accepted proposals the round costs

```
    round = draft + (a + 1) * T_target
    ms/token = T_target + draft / (a + 1)
```

with `T_target` the plain-decode cost of one token and `draft` the block cost.
That is why the measured result is a loss and not a small one: the second term is
strictly positive, so **sequential verification cannot exceed 1.0x, whatever the
drafter does.** Making the drafter free would only recover the 0.82x to 1.0x.

Measured inputs (Ryzen 9 5900XT, 32 threads, greedy, Inkling-2-Mini Q2_K_XL,
after the SITU change):

| quantity | value | source |
| --- | --- | --- |
| `T_target` (plain decode) | 188 ms/token (5.22-5.33 tok/s) | README |
| `draft` per block | 49.1 ms (block 22.6, LM head 14.8, Markov 11.7) | README |
| accepted per block | 2.52 of 7 (164 of 455 over 7 prompts) | README |
| tokens per block | 3.52 | derived: 164/65 blocks + 1 |
| `--spec` measured | 243 / 268 ms/token (4.37 / 3.99 tok/s) | README |
| model of the loop above | 188 + 49/3.52 = 202 ms/token | this note |

The model predicts 202 ms where the run measured 243, so the loop carries about
40 ms/token the formula does not name: `s.pick()` over the vocabulary per token,
the commit bookkeeping, and the drafter's `push()` of the taps. Any design has to
pay that too, so it is carried as `+ 40` below.

## 2. The only lever that can beat 1.0x

One target forward must produce the logits of several candidate positions, or no
share of the work is saved. That is a batched verification pass over the
candidate chain: row 0 is the already-known token, rows 1..B are the proposals,
and row `i`'s argmax verifies candidate `i+1`. Rows are causal and known in
advance, so the pass is a normal batched forward. The bonus token comes from the
last accepted row, so a round is one draft plus one batched pass.

With `rows = B` and `tokens = 1 + a`, and `T_batch = q * T_target`:

```
    ms/token = q * T_target * B / (1 + a) + draft / (1 + a) + overhead
```

Rows are the proposals, not the proposals plus an anchor: row 0 is candidate 1,
whose verifier (the previous round's last row) already produced the logits it is
compared against, and the bonus token comes from the last accepted row's argmax.
So a block of B candidates costs B rows and yields 1 + a tokens. Break-even
against `T_target + overhead` therefore needs

```
    q <= [ T_target*(1+a) - draft ] / [ T_target * B ]
       = (1+a)/B - draft/(T_target * B)
```

### What that requires, for the acceptance this drafter actually has

| proposals `B` | accepted `a` | rows/token = B/(1+a) | required `q` = T_batch/T_target |
| --- | --- | --- | --- |
| 7 | 2.52 (36%, measured) | 1.99 | **0.47** |
| 7 | 5.0 (71%) | 1.17 | 0.82 |
| 4 | 2.9 (72%) | 1.03 | 0.91 |
| 4 | 3.4 (85%) | 0.91 | 1.04 |

And what `q` is available, from measurements already in the tree:

| verification design | per-position cost | `q` |
| --- | --- | --- |
| sequential (today) | 188 ms | 1.00 |
| batched rows, 4-token tile (measured: 1436 ms for 7 positions vs 7 x 242) | 205 ms on that model | 0.85 |
| batched rows + in-block expert grouping (2.23x stream ratio at 7 positions on 58% expert share: 0.58/2.23 + 0.42) | estimate | 0.58 |

So the two sides miss each other at today's acceptance (needs `q` <= 0.47,
best available 0.58) and meet near 70% block acceptance, where plain batched rows
at 0.85 are a near miss and grouped verification at 0.58 clears it. **Block
acceptance, not kernel speed, is the binding constraint.**

This also explains the attempt that was built and removed: it ran a 7-row pass
for 3.52 tokens, i.e. 2.27 rows per token, and measured 0.61-0.66x. The arithmetic
in section 2 predicts 0.50-0.60x from the same inputs. It was not a bad
implementation; the acceptance rate made it impossible.

## 3. Designs, and why each one does or does not clear the bar

**A. Batched verification of the candidate chain (the design in section 2).**
Needs ~70% block acceptance and grouped-expert verification at `q` = 0.58.
Today: 36% overall, 57% on the best code prompt. Verdict: **not shippable now**;
worth re-testing only after the acceptance work below.

**B. Fewer proposals, better ratio.** `B` = 4 gives rows/token 1.18-1.28 instead
of 2.27, at the cost of running the drafter block (49 ms, dominated by 251 MiB of
weights read per block) every 3-4 tokens instead of every 3.5. At `B` = 4 and the
measured 72% slot acceptance, on the basis of the removed pass (205 ms per
position): (205 x 5)/3.9 = 263 ms, plus 49/3.9 = 13 ms, i.e. 276 ms per token
against 188. Verdict: **no** without grouped experts; with them `q` = 0.58 gives
(205 x 0.58 x 5)/3.9 + 13 = 165 ms, i.e. 1.14x.

**C. Doubling passes (2 rows, then 4, then 8).** Reduces wasted rows only after a
pass already ran, and small passes lose the tile efficiency that made batching
1.18x. Wasted rows stay close to `(B+1) - (a+1)`. Verdict: **no measurable
headroom**; the latency per round also grows with each pass.

**D. A cheaper drafter alone.** Capped at 1.0x by section 1. It is still worth
doing for its own sake (the tile-8 Q8_0 emitter took projections from 14.2 to
12.1 ms/block), but it cannot make `--spec` a speedup.

**E. Redefine the contract: "same as batched greedy", not "same as token-by-token
greedy".** The removed attempt already measured that batched projections round
differently and flip tokens on prose prompts. Shipping this means two modes with
different output, and the second mode's output is not what `--spec` promises
today. Verdict: **a product decision, not an optimisation**; it must not be taken
by quietly relaxing the identity gate.

## 4. The acceptance work, which is the actual blocker

Acceptance is the number to move, and the tree already has the instruments:

- Per-slot counts print at the end of every run (`[spec slots] 1:48/65 2:35/47
  ...`), so a change can be judged block by block.
- Acceptance is 57% on the best code prompt and 14% on prose. If the target
  workload is code, the arithmetic above already sits near the 70% line.
- The drafter already has one measured win available per the README table: the
  anchor norm, the rope order and the `markov_w2` Q8_0 re-pack are at their
  measured-best settings, so the next acceptance levers are model-side (a
  different drafter, a longer block, or verification with a tolerance that the
  identity gate does not allow).

## 5. The cheapest falsifying experiment

Before any engine change:

1. **Rows per token.** Run 3 prompts (2 code, 1 prose) x 64 greedy tokens with
   `--spec` and read `[spec blocks]`, `[spec slots]`. Compute
   `rows/token = proposed / (blocks + accepted)` — one row per proposal, one
   token per accepted proposal plus the bonus. **Kill criterion: above 1.6, the
   design cannot pay at any realistic `q`.**

   **Run** (`Inkling-2-Mini-GSQ-RCO-IQ3_S` + `dspark-Inkling-2-Mini-Q8_0`, greedy,
   16 threads, 64 tokens each):

   | prompt | blocks | proposed | accepted | rows/token | `--spec` |
   | --- | --- | --- | --- | --- | --- |
   | `def quicksort(a):` | 12 | 84 | 53 (63%) | **1.31** | 484.6 ms/token |
   | `int fib(int n) {` | 17 | 119 | 47 (39%) | **1.86** | 470.3 ms/token |
   | `Why does a compiler inline small functions?` | 28 | 196 | 37 (19%) | **3.06** | 483.9 ms/token |

   Mean 2.08 rows per token. **G1 fails**: the gate clears only on the strongest
   code prompt (63% acceptance, 1.31) and misses on the second code prompt (1.86)
   and the prose prompt (3.06). The per-slot counts say the same thing from the
   other side: prompt 1 accepted 11/12 at slot 1, prompt 3 accepted 21/28 and
   then collapsed (12/20, 4/12, 0/4). Note also that this run's block costs
   77-79 ms against the 49.1 ms recorded at 32 threads, so `draft/T` here is
   0.18, not the 0.26 the section 2 table assumes.
2. **`q` for grouped verification.** A bench-only pass over the 8 rows of one
   block, with the expert work grouped by expert id (the routing log already
   shows 25.1 distinct experts over 7 positions, 2.23x fewer bytes). Measure the
   pass against 8 sequential forwards on the same 8 tokens. **Kill criterion:
   `q` above 0.60.**
3. Only if both pass: build it behind `--spec-batched` and run gate G4 below.

Both experiments are offline and reversible; neither touches the forward pass.

## 6. Gates for any implementation

| gate | what it measures | pass condition | if it fails |
| --- | --- | --- | --- |
| G1 | rows per token from `[spec blocks]`/`[spec slots]` | <= 1.6 on the 3-prompt set | stop; do not write the pass |
| G2 | `q` of the batched verification pass | <= 0.60 (grouped) | stop; the expert share cannot be removed |
| G3 | identity | emitted ids equal plain greedy on the 7 prompts x 48 tokens, byte for byte, via `MOKSHA_DUMP_IDS` | keep the two modes apart and say so; never relax the existing `test_spec_identity` |
| G4 | end-to-end | >= 1.15x plain decode on >= 3 prompts, two runs each | remove the code, as the 7-row pass was removed |

G3 is the one that cannot be traded: `tests/test_spec_identity.cpp` already runs
the shipped CLI twice and requires `--spec` to commit exactly plain greedy's ids.
If a batched pass moves a single commit, the fast path is a different mode and
must be named, documented and gated as one.

## 7. Verdict

Do not build the batched verification pass. Experiment 1 ran on 2026-12-09 and
G1 failed: 2.08 rows per token on the three-prompt set, against a 1.6 gate, with
only the strongest code prompt clearing it. At that ratio the pass needs
`q` <= 0.47 and the best estimate available is 0.58. The question is now a
drafter question, not a verification question: at ~70% block acceptance the same
design lands at `q` <= 0.82, which grouped verification clears. Nothing else in
this note needs to be re-measured until a drafter accepts at that rate.
