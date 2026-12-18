# ProceduralAImemory

```
python3.13 -m pip install -r requirements.txt
python3.13 run_all.py                                             everything (about 35 min + the register training)
python3.13 procedures.py --library runs/<time>/library.npz        only the machine, reusing a compiler run
```

## First run (Dec 18 2026, `runs/20261218-083409`): what it showed

**Compiler (12.2 min).**

| | KL per token, unseen text | top token unchanged | facts (0.80 before) | worst wrong cue |
| --- | --- | --- | --- | --- |
| narrow (v2) | 0.29 | 0.774 | 0.67 | 0.24 |
| wide | 0.14 | 0.841 | 0.73 | 0.29 |
| wide + null-space | 0.14 | 0.841 | 0.73 | 0.29 |
| LoRA | 0.0054 | 0.974 | 0.80 | 0.90 |

* **Wide protection halved the leak but did not close it.** It also cost cued hits: capital fell from 0.86 to 0.52.
  Refining kept step 0 (the closed form) in every wide block.
* **The null-space changed nothing.** Ridge over 3,400 background rows had already pushed the detectors off the top
  directions.
* **LoRA is still quiet but cue-blind.** It never saw a wrong-cue frame as a negative.

**The register is decodable but not usable.** Ridge from block 20 to the slot at block 8 lets a held-out word survive
a copy frame 100% of the time. That test turned out too easy: every block and every ridge strength scored about 1.00.
Used for real work, it fails:

| | text | register | oracle register (the word's true state in the slot) |
| --- | --- | --- | --- |
| opposite twice | 0.78 | 0.65 | 0.82 |
| young of female | 0.80 | 0.30 | 0.70 |
| past of opposite | 0.90 | **0.05** | 0.75 |
| opposite of past | 0.70 | 0.40 | 0.60 |
| kind of capital | 0.91 | 1.00 | 0.94 (constant answer: not evidence) |

* **next, iterated:**
  * text: 0.74 → 0.65 → 0.53 → 0.48 → 0.38 → 0.38 at k = 1..6. That is better than independent compounding
    (0.74⁶ ≈ 0.16), but correlated errors could also explain it.
  * register: 0.67 at k=1, then 0.02 as soon as the register is used.
* **Compiled next (plunk):** about 0.58 on its own families. On letters, planets and notes it scored 0: it did not
  generalise.
* **Bug.** The one-pass prompting baselines in sections 3 and 4 had a slot token (" thing") appended after
  "Answer:" and "Steps:", so their 0.00s are void. Gemini found it, ChatGPT confirmed it.
* **Contamination.** The register had been fitted partly on relation answers that are also used in the tests
  (ChatGPT's catch).

## Second run (Dec 18 2026, same folder, `procedures.txt` overwritten): what it showed

* **The learned registers carry "what to say", not "what it is".** Both pass copy at 1.00, and both collapse as
  soon as a computed answer is fed back: iterated next scored 0.92 at k=1 and 0.00 at k=2. Copying is a degenerate
  test: any state that makes the model say X passes it. The likely failure, not yet verified per task, is that the
  re-entered state makes the next frame repeat X instead of operating on X.
* **The register trained for use kept step 0.** Validation never improved, so it is the ridge register again. That
  arm is untested, not refuted.
* **The word's own slot state works.** The oracle register means: take the top token and write that word's true
  state in the slot. With it, iterated next on the fit sequences went 0.75, 0.79, 0.67, 0.71, 0.65, 0.73 for k = 1..6,
  as good as text (0.92 → 0.59) and as good as one pass of prompting (0.83 → 0.68). So snapping the result onto the
  word manifold, with no text decoded, is the register that works here.
* **Equivalence is low even for the oracle slot.** A single slot at block 8 gives the same next token as the word
  written as text only 55% of the time under next and 62% under opposite (on nouns, where next is ill-defined, so this
  is a noisy measure).
* **Iteration does not beat asking directly.** The fixed one-pass baselines:
  * fit sequences: 0.83 → 0.68
  * held-out sequences: 0.55 → 0.17

  Iterated text is no better.
* **Counting failed.** The loop only works at k=1, because the register dies after that. The latent stop is near zero.
* **The compiled next (plunk) works on its own families, with no examples in the frame.** It scored 0.88 → 0.55 over
  six steps through text, on 4.4% top-token change on unseen text. It scored 0 on letters, planets and notes. All its
  fit families were calendar or counting sequences (Gemini's point), so this does not yet separate domain from method.

## What changed after it (this code)

* **The one-pass baselines are fixed.**
* **The register is clean.** The ridge register is fitted on copying only, with nouns that appear in no test. Test
  nouns are a third split it never touches.
* **Computational equivalence is measured.** For held-out nouns: under copy, next and opposite, does the register give
  the same next token as the word itself? The same is measured for the oracle slot. Reading a representation and
  computing with it are scored separately.
* **A register trained for use.** R is fitted again by gradient through the frozen model, so that the next-token
  distribution after the register matches the one after the word, under copy, next and opposite. Episodes are copying
  fit nouns and next on days, months, numbers and ordinals. It is stopped on validation nouns and scored on test nouns
  and held-out sequences. Both registers run the whole suite.
* **An oracle register in the iterations,** which separates the register's loss from the slot's.
* **Sequences reported separately** for fit families and held-out ones (seasons, letters, planets, notes).
* **A latent stop.** Counting can stop when the target is the nearest of the sequence's own words to the register,
  not only when the model's top token reads it. ChatGPT noted that the old stop rule was lexical.

## What this is about

Procedural memory is a memory of computations: not what was seen, but how to do something. The 2026 papers store it
as weights produced by a trained generator:

* **LatentSkill** (arXiv 2606.06087): a hypernetwork, pretrained on 171K skill documents, turns skill text into LoRA
  adapters for a frozen Qwen3-8B.
* **Weight-Space In-Context RL** (arXiv 2612.24990): a context model writes the weights of a small policy from
  experience.

**ReusableThoughtCompiler** compiled operations from the model's own in-context episodes, with no generator. Its
second run showed what that gives so far: cue-routed lookup.

* **One step only.** Two cues in one pass: 0. Chains worked only through a decoded word.
* **Bound to its training families.** "Berlin drask" gave "instrument".
* **Leaky.** On unseen text it changed a quarter of the top tokens.

A procedure needs more than that: somewhere to keep what it has done so far, a loop, and a way to stop. So this repo
builds a tiny machine inside a frozen Qwen:

| part | what it is here |
| --- | --- |
| instructions | operations: taught in context, or compiled into a W_up patch |
| a register | a learned linear map R that carries the result of one step into the next step's slot, with no word decoded |
| a loop | the same operation applied k times through the register |
| a stop rule | keep going until the model's own reading of the register is the target, then report how many steps |

## The four measurements

**1. The register.** R maps the state at the answer position (a late block: what the model is about to say) to the
state a word has at block 8 when it stands in a slot. That is the frame LooseQualia and MemoryOfMemoryIndex write
into. R is ridge regression, fitted on about 3,000 copy episodes and on the model's own correct answers to the six
operations. The source block and the ridge strength are chosen on held-out words.

Scored: does a held-out word survive the trip? Compared with writing the word's true state into the slot (the
oracle), and with the word as text.

**2. Compositions through the register.** The five ThoughtAlgebra compositions:

* zorp(zorp(hot)) = hot
* plim(vurn(bull)) = calf
* vlorb(zorp(buy)) = sold
* zorp(vlorb(buy)) = sold
* drask(blick(France)) = city

Each is run four ways:

* text chain: the intermediate word decoded and fed back
* register chain: the intermediate passed as a state, never decoded
* oracle-register chain: the decoded word written into the slot as its true state, to separate R's error from the
  slot's
* one pass of prompting

With `--library` (run_all does this), the same is run again with the compiled patches, on bare frames with no
examples.

**3. next applied k times.** next is taught by examples from other sequences, so a letters task is taught with
days and months. It is applied k = 1..6 times to days, months, numbers, ordinals, seasons, letters, planets and
notes, through text and through the register. The comparison is one pass of prompting ("Start: C / Steps: 4 /
Answer:"), which small models often get wrong as k grows.

**4. Stopping.** "How many steps from Monday to Thursday?" The loop applies next through the register until the
model's reading of the register is Thursday, then reports the count. It is compared with one pass of prompting
("From: Monday / To: Thursday / Steps:").

**5. A compiled next.** next is compiled into a patch under the made-up word plunk:

* fitted on days, months, numbers and ordinals
* stopped on seasons
* scored on letters, planets and notes, which it never saw

It is run with no examples in the frame, iterated through text and through the register. Its side effects on unseen
text are also measured.

**Before all of this, the compiler (part 3 of the plan) is rerun with three protections** compiled from the same
episodes:

* narrow (v2): 20 texts, as before
* wide: the same plus the model's own continuations of about 45 more prompts, thousands of tokens
* wide + null-space: wide, with the detectors made blind to the 64 directions ordinary text uses most

They are scored on unseen text: KL, how often the top token is unchanged, 30 facts in ordinary phrasing, and the full
wrong-cue matrix. LoRA is still the control. The goal is compiled-level cue specificity with LoRA-level quiet on
ordinary text. In v2 neither method had both.

One change from ReusableThoughtCompiler: past tense is cued by **vlorb**, not tesk, because the patched model read
"tesk" as "task".

## How to read it

* **register ≈ oracle register ≈ text:** a result can pass between steps without becoming a word. That is the
  precondition for procedures that run in the model's state.
* **register far below oracle register:** R is the bottleneck, not the slot. The fix is a better re-entry map.
* **oracle register far below text:** a word written into the slot is not read like the word itself.
  MemoryOfMemoryIndex's gate (0.91 in the top 10) says this should be fine.
* **iterated next beats one pass as k grows:** a loop around a small operation does what the model cannot do in
  one go. That is a procedure made of a body plus a loop, not a lookup.
* **counting by recognition beats one pass:** a stop rule read from the model's own state works.
* **compiled next on letters, planets and notes:** whether a compiled body generalises to sequences it never saw.
  Compare with v2's family-bound lookups.

## Next

The index: record (state, sequence of operations, did it work) for each episode, and learn which sequence to run
for a new problem. That is the GCML planner (forward and inverse models over actions), with operations as its
actions.

## Files

* `run_all.py`: everything
* `compiler.py`: the compile, protection variants, LoRA control and side-effect checks (ReusableThoughtCompiler v2
  plus the variants)
* `procedures.py`: register, compositions, iteration, counting, compiled next
* `lm.py`: read, add, write and patch on a frozen Qwen
* `data.py`: relations, compositions, sequences, background and test texts
* `test_pam.py`: plumbing tests (`python -m unittest test_pam`)

Options: `procedures.py --kmax 6 --per-k 6 --vocab 3000 --no-compile`, `compiler.py --null-k 64 --lora-steps 200`.

MIT licence. Qwen3 is Apache 2.0.
