# ProceduralAImemory

**Status: written by Claude (Opus 5.5) and tested only on a random tiny model (the plumbing). It has not run on Qwen
yet. There are no results here yet.**

```
python3.13 -m pip install -r requirements.txt
python3.13 run_all.py
```

One command, Qwen3-1.7B (the pinned checkpoint the other repos use), float32 on a 12 GB card. Everything goes to one
`runs/<time>/` folder: `report.txt` (compiler), `procedures.txt` (the machine), the `.json` files behind them,
`library.npz` and `texts.json`.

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
