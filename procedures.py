"""ProceduralAImemory, parts 1 and 2: a tiny machine inside a frozen Qwen.

    python procedures.py                                 registers, compositions, iterated procedures, stopping
    python procedures.py --library runs/<time>/library.npz   also run the compositions with compiled patches
    python procedures.py --tiny                          random tiny model, plumbing only

A procedure is not a lookup. It needs somewhere to keep what it has done so far, a loop, and a way to stop.
ReusableThoughtCompiler's operations had none of these: two cues in one pass gave 0, and chains only worked
through a decoded word. So:

1. A REGISTER. A learned linear "re-entry" map R takes the state at the answer position (what the model is about
   to say, late in the network) and turns it into the state a word has at block 8 when it stands in a slot. Written
   into the slot of the next frame, it carries the intermediate result with no word decoded anywhere. This is
   Coconut's continuous thought, aimed at the slot frames of LooseQualia and MemoryOfMemoryIndex.
   Measured: does a held-out word survive the trip (copy frame), against writing the word's true state (oracle
   slot) and against the word as text.

2. COMPOSITION THROUGH THE REGISTER. The five ThoughtAlgebra compositions (opposite twice, young of female, past
   of opposite, opposite of past, kind of capital), each done as a text chain, a register chain, an oracle-register
   chain (the decoded word written as its true state: isolates R's own loss), and one pass of prompting.

3. ITERATION WITH A COUNTER, THE FIRST PROCEDURE. "next" taught by examples from OTHER sequences (days, months,
   numbers... for letters), applied k = 1..6 times: through text, through the register, against one pass of
   prompting ("Start: C / Steps: 4 / Answer:"). Optionally a compiled "plunk" = next patch (fit on days, months,
   numbers, ordinals; stopped on seasons; scored on letters, planets, notes) run the same ways.

4. STOPPING BY RECOGNITION. "How many steps from Monday to Thursday?": iterate next through the register until the
   model's own reading of the register is the target, and count. Against one pass of prompting.

Every answer is checked automatically against the sequence or the relation, never against the model.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import compiler as C
import data as Dt
import lm as L

HERE = os.path.dirname(os.path.abspath(__file__))
NEUTRALS = (" thing", " something", " stuff")
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _hs(o):
    return o[0] if isinstance(o, (tuple, list)) else o


class Machine:
    def __init__(self, lm, a, folder):
        self.lm, self.a, self.folder = lm, a, folder
        self.rng = np.random.default_rng(a.seed)
        self.read = min(8, lm.n - 2)
        self.neutral = next(w for w in NEUTRALS if len(lm.enc(w)) == 1) if not a.tiny else " thing"
        self.neutral_id = lm.enc(self.neutral)[0]
        self.res = {}
        self._ws = {}

    # ------------------------------------------------------------------ frames and one forward pass
    def ids(self, before, after, word=None):
        """(ids, slot position or None). word=None leaves a slot for a register."""
        b, a_ = self.lm.enc(before), self.lm.enc(after)
        if word is None:
            return b + [self.neutral_id] + a_, len(b)
        return b + self.lm.enc(" " + word.strip()) + a_, None

    def op_frame(self, cue, demos, word=None):
        before = "".join(f"Word: {x}\n{cue}: {y}\n\n" for x, y in demos) + "Word:"
        return self.ids(before, f"\n{cue}:", word)

    @torch.no_grad()
    def run(self, rows, writes=None, read=(), batch=32, lib=None, keep=0):
        """rows: list of (ids, slot). writes: list of raw vectors (or None) for the slots, written after block
        self.read. -> dict(top [n], tops, states {layer: [n, d]} at the last position)."""
        lm = self.lm
        n = len(rows)
        top = np.zeros(n, np.int64)
        tops = [None] * n
        states = {l: np.zeros((n, lm.d), np.float32) for l in read}
        keep_ids = np.zeros((n, keep), np.int64)
        keep_lp = np.zeros((n, keep), np.float32)
        by = {}
        for i, (ids, _) in enumerate(rows):
            by.setdefault(len(ids), []).append(i)
        cur, got = {}, {}

        def write(m, i, o):
            if not cur.get("rows"):
                return None
            h = _hs(o).clone()
            for j, (pos, v) in cur["rows"]:
                h[j, pos] = v
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hooks = [lm.layers[self.read].register_forward_hook(write)]
        for l in read:
            hooks.append(lm.layers[l].register_forward_hook(
                lambda m, i, o, l=l: got.__setitem__(l, _hs(o)[:, -1].float().cpu())))
        try:
            ctx = lm.library(lib) if lib else torch.no_grad()
            with ctx:
                for part_all in by.values():
                    for s in range(0, len(part_all), batch):
                        part = part_all[s:s + batch]
                        cur["rows"] = [(j, (rows[i][1], torch.as_tensor(writes[i], device=lm.dev, dtype=lm.dtype)))
                                       for j, i in enumerate(part) if writes is not None and writes[i] is not None]
                        x = torch.tensor([rows[i][0] for i in part], device=lm.dev)
                        h = lm.model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
                        lp = torch.log_softmax(lm.model.lm_head(h).float(), -1)
                        v, ix = lp.topk(3, -1)
                        if keep:
                            kv, ki = lp.topk(keep, -1)
                            keep_ids[part], keep_lp[part] = ki.cpu().numpy(), kv.cpu().numpy()
                        for j, i in enumerate(part):
                            top[i] = int(ix[j, 0])
                            tops[i] = [(lm.word(t).strip(), round(float(np.exp(p)), 3))
                                       for t, p in zip(ix[j].tolist(), v[j].tolist())]
                            for l in read:
                                states[l][i] = got[l][j].numpy()
        finally:
            for h in hooks:
                h.remove()
            cur.clear()
        return dict(top=top, tops=tops, states=states, keep_ids=keep_ids, keep_lp=keep_lp)

    @torch.no_grad()
    def decode(self, rows, n=4, lib=None):
        """Greedy continuation of each row (no slots), first word of it."""
        lm = self.lm
        out = [""] * len(rows)
        by = {}
        for i, (ids, _) in enumerate(rows):
            by.setdefault(len(ids), []).append(i)
        ctx = lm.library(lib) if lib else torch.no_grad()
        with ctx:
            for part in by.values():
                x = torch.tensor([rows[i][0] for i in part], device=lm.dev)
                g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n,
                                      do_sample=False, pad_token_id=getattr(lm.tok, "eos_token_id", None) or 0)
                for j, i in enumerate(part):
                    out[i] = L.first_word(lm.tok.decode(g[j, x.shape[1]:].tolist(), skip_special_tokens=True))
        return out

    def word_states(self, words):
        """The state a word has after block self.read at its last token in "Word: <word>": what a register writes."""
        new = [w for w in dict.fromkeys(words) if w not in self._ws]
        if new:
            r = self.run([self.ids("Word:", "", w) for w in new], read=[self.read])
            for w, s in zip(new, r["states"][self.read]):
                self._ws[w] = s
        return np.stack([self._ws[w] for w in words])

    def hit(self, top, answers):
        return int(top) in {self.lm.first(x) for x in answers}

    # ------------------------------------------------------------------ 1. the register
    def copy_demos(self, avoid, k=3):
        pool = [w for w in self.vocab if w not in avoid]
        return [(w, w) for w in self.rng.choice(pool, size=k, replace=False)]

    def fit_register(self):
        """R: ridge from the answer state at a late block to the word's state in a slot at block 8, fitted ONLY on
        copying nouns that appear in no test (no sequence item, no relation word, no composition word)."""
        lm, a = self.lm, self.a
        with open(os.path.join(HERE, "data", "words.json"), encoding="utf-8") as f:
            words = json.load(f)["w"]
        banned = {w.lower() for fam in Dt.SEQUENCES.values() for w in fam[0]}
        banned |= {w.lower() for pairs in Dt.R.values() for x, y, _ in pairs for w in (x, y)}
        banned |= {w.lower() for c in Dt.COMPOSITES.values() for x, acc in c["items"] for w in [x] + acc}
        self.vocab = [w for w in words if w.isalpha() and w.lower() not in banned][:a.vocab]
        perm = self.rng.permutation(len(self.vocab))
        n8 = max(len(perm) // 8, 8)
        self.test_words = [self.vocab[i] for i in perm[:n8]]
        self.val_words = [self.vocab[i] for i in perm[n8:2 * n8]]
        self.fit_words = [self.vocab[i] for i in perm[2 * n8:]]
        cands = sorted({lm.n - 1, lm.n - 4, lm.n - 8} - {l for l in range(self.read + 1)})
        src = {}
        for name, ws in (("fit", self.fit_words), ("val", self.val_words), ("test", self.test_words)):
            rows = [self.op_frame("same", self.copy_demos({w}), w) for w in ws]
            r = self.run(rows, read=cands)
            ok = np.array([self.hit(t, [w]) for t, w in zip(r["top"], ws)])
            src[name] = (ws, r["states"], ok)
        self.copy_src = src
        fw, fs, fok = src["fit"]
        if fok.sum() < 50:                        # a model that cannot copy (the tiny test model): use every word
            say("WARNING: fewer than 50 words were copied correctly; fitting the register on all of them")
            fok = np.ones_like(fok)
        Ytrain = self.word_states([w for w, o in zip(fw, fok) if o])
        vw, vs, _ = src["val"]
        best, table = None, {}
        for l in cands:
            for lam in a.lams:
                W, xm, ym = ridge(fs[l][fok], Ytrain, lam)
                acc = self.copy_fidelity(vw, (vs[l] - xm) @ W + ym)
                table[f"{l}/{lam}"] = acc
                if best is None or acc > best[0]:
                    best = (acc, l, lam, W, xm, ym)
        _, l, lam, W, xm, ym = best
        self.R = (l, W.astype(np.float32), xm.astype(np.float32), ym.astype(np.float32))
        self.registers = {"ridge": self.R}
        tw, ts, tok = src["test"]
        rec = dict(source_block=l, ridge=lam, trained_on=int(len(Ytrain)), test_words=len(tw),
                   copy_through_register=self.copy_fidelity(tw, self.to_register(ts[l])),
                   copy_through_oracle_slot=self.copy_fidelity(tw, self.word_states(tw)),
                   copy_as_text=float(np.mean(tok)), table=table)
        rec["equivalence"] = self.equivalence(tw, ts[l])
        self.res["register"] = rec
        say(f"register (ridge): block {l} -> slot at block {self.read}; copy {rec['copy_through_register']:.2f} "
            f"(oracle slot {rec['copy_through_oracle_slot']:.2f}, text {rec['copy_as_text']:.2f}); "
            f"same next token as text under other operations: {rec['equivalence']}")

    # ------------------------------------------------------------------ computational equivalence
    def probes(self):
        """Operations used to ask whether a state BEHAVES like its word: copy, next, opposite."""
        nd = self.next_demos("none")
        return {"copy": ("same", lambda w: self.copy_demos({w})), "next": (Dt.NEXT_CUE, nd),
                "opposite": (Dt.CUES["opposite"], self.rel_demos("opposite"))}

    def probe_rows(self, words):
        """For each word and probe: (text frame, slot frame) with the same examples."""
        out = []
        for w in words:
            for name, (cue, dfn) in self.probes().items():
                d = dfn(w)
                out.append((name, self.op_frame(cue, d, w), self.op_frame(cue, d, None)))
        return out

    def equivalence(self, words, src_states, R=None):
        """How often the next token after the register equals the next token after the word itself, per probe,
        and the same for the word's true state written in the slot."""
        R = R or self.R
        regs = self.to_register(src_states, R)
        pr = self.probe_rows(words)
        P = len(self.probes())
        txt = self.run([t for _, t, _ in pr])["top"]
        reg = self.run([s for _, _, s in pr], writes=[regs[k // P] for k in range(len(pr))])["top"]
        orc = self.run([s for _, _, s in pr], writes=[v for v in self.word_states([words[k // P] for k in range(len(pr))])])["top"]
        out = {}
        for name in self.probes():
            ix = [k for k, (n, _, _) in enumerate(pr) if n == name]
            out[name] = dict(register=float(np.mean(txt[ix] == reg[ix])), oracle_slot=float(np.mean(txt[ix] == orc[ix])))
        return out

    def train_for_use(self):
        """Fit R again, this time so that the register BEHAVES like the word: the next-token distribution after the
        register, under copy / next / opposite, should match the one after the word as text. Gradient through the
        frozen model into R only. Episodes: copying fit nouns and next on the fit sequences (days, months, numbers,
        ordinals). Stopped on validation nouns and seasons. Scored on test nouns and held-out sequences."""
        lm, a = self.lm, self.a
        l, W0, xm, ym0 = self.registers["ridge"]
        eps = []                                  # (source state, word)
        fw, fs, fok = self.copy_src["fit"]
        for k in self.rng.permutation(len(fw))[:a.use_copy]:
            if fok[k] or self.a.tiny:
                eps.append((fs[l][k], fw[k]))
        for fam in Dt.SEQ_FIT:
            items, _ = Dt.SEQUENCES[fam]
            pairs = [(x, Dt.step(fam, x, 1)) for x in items if Dt.step(fam, x, 1)]
            r = self.run([self.op_frame(Dt.NEXT_CUE, self.next_demos(fam)(x), x) for x, _ in pairs], read=[l])
            for k, (x, y) in enumerate(pairs):
                if self.hit(r["top"][k], [y]) or self.a.tiny:
                    eps.append((r["states"][l][k], y))
        pr = self.probe_rows([w for _, w in eps])
        P = len(self.probes())
        K = 64
        tgt = self.run([t for _, t, _ in pr], keep=K)
        dev = lm.dev
        W = torch.nn.Parameter(torch.as_tensor(W0, device=dev).clone())
        c = torch.nn.Parameter(torch.as_tensor(ym0, device=dev).clone())
        xm_t = torch.as_tensor(xm, device=dev)
        H = torch.as_tensor(np.stack([h for h, _ in eps]), device=dev)
        opt = torch.optim.Adam([{"params": [W], "lr": a.use_lr * float(W.detach().abs().mean())},
                                {"params": [c], "lr": a.use_lr * float(c.detach().abs().mean())}])
        lm.model.requires_grad_(False)
        vw, vs, _ = self.copy_src["val"]
        val_words, val_src = list(vw[:a.use_val]), vs[l][:a.use_val]

        def score():
            R = (l, W.detach().cpu().numpy(), xm, c.detach().cpu().numpy())
            e = self.equivalence(val_words, val_src, R)
            return float(np.mean([v["register"] for v in e.values()])), R
        best, trace = None, []
        every = max(a.use_steps // 6, 1)
        cur = {}

        def write(m, i, o):
            h = _hs(o).clone()
            h[0, cur["pos"]] = cur["v"].to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        for step in range(a.use_steps + 1):
            if step % every == 0 or step == a.use_steps:
                v, R = score()
                trace.append((step, v))
                if best is None or v > best[0] + 1e-9:
                    best = (v, step, R)
            if step == a.use_steps:
                break
            hk = lm.layers[self.read].register_forward_hook(write)
            try:
                with torch.enable_grad():
                    loss = 0.0
                    pick = self.rng.choice(len(pr), size=min(16, len(pr)), replace=False)
                    for k in pick:
                        ids, pos = pr[k][2]
                        cur["pos"] = pos
                        cur["v"] = (H[k // P] - xm_t) @ W + c
                        h = lm.model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0, -1]
                        lp = torch.log_softmax(lm.model.lm_head(h).float(), -1)
                        ti = torch.as_tensor(tgt["keep_ids"][k], device=dev)
                        tp = torch.softmax(torch.as_tensor(tgt["keep_lp"][k], device=dev), -1)
                        loss = loss - (tp * lp[ti]).sum() / len(pick)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            finally:
                hk.remove()
        self.registers["trained for use"] = best[2]
        tw, ts, _ = self.copy_src["test"]
        rec = dict(episodes=len(eps), steps=a.use_steps, step_kept=best[1], validation_by_step=trace,
                   copy_through_register=self.copy_fidelity(tw, self.to_register(ts[l], best[2])),
                   equivalence=self.equivalence(tw, ts[l], best[2]))
        self.res["register trained for use"] = rec
        say(f"register trained for use: validation agreement {trace[0][1]:.2f} -> {best[0]:.2f} (step {best[1]}); "
            f"test copy {rec['copy_through_register']:.2f}; same next token as text: {rec['equivalence']}")

    def copy_fidelity(self, words, vecs):
        rows = [self.op_frame("same", self.copy_demos({w}), None) for w in words]
        r = self.run(rows, writes=list(vecs))
        return float(np.mean([self.hit(t, [w]) for t, w in zip(r["top"], words)]))

    def to_register(self, states, R=None):
        l, W, xm, ym = R or self.R
        return (states - xm) @ W + ym

    # ------------------------------------------------------------------ steps of a procedure
    def step_text(self, words, cue, demo_fn, lib=None):
        rows = [self.op_frame(cue, demo_fn(w), w) for w in words]
        r = self.run(rows, read=[self.R[0]], lib=lib)
        return self.decode(rows, lib=lib), r

    def step_register(self, regs, cue, demo_fn, avoid, lib=None):
        rows = [self.op_frame(cue, demo_fn(av), None) for av in avoid]
        return self.run(rows, writes=list(regs), read=[self.R[0]], lib=lib)

    def chain(self, xs, steps, lib=None):
        """steps: [(cue, demo_fn)]. Returns final tops for text / register / oracle-register chains."""
        out = {}
        # text: each answer decoded and fed back as a word
        cur = list(xs)
        for cue, demo in steps:
            words, r = self.step_text(cur, cue, demo, lib)
            cur = [w or "thing" for w in words]
        out["text"] = r["top"]
        out["text_words"] = cur
        # register: first step reads the word; then states only
        cur_w = list(xs)
        r = self.step_text(xs, steps[0][0], steps[0][1], lib)[1]
        for cue, demo in steps[1:]:
            regs = self.to_register(r["states"][self.R[0]])
            r = self.step_register(regs, cue, demo, cur_w, lib)
        out["register"] = r["top"]
        # oracle register: the decoded word, written into the slot as its true state
        words, r = self.step_text(xs, steps[0][0], steps[0][1], lib)
        for cue, demo in steps[1:]:
            ww = [w or "thing" for w in words]
            r = self.step_register(self.word_states(ww), cue, demo, ww, lib)
            words = self.decode([self.op_frame(cue, demo(w), w) for w in ww], lib=lib)
        out["oracle register"] = r["top"]
        return out

    # ------------------------------------------------------------------ 2. compositions
    def rel_demos(self, rel):
        def f(w):
            avoid = {str(w).lower()}
            pairs = [(x, y) for x, y, _ in Dt.R[rel] if x.lower() not in avoid and y.lower() not in avoid]
            idx = self.rng.choice(len(pairs), size=min(5, len(pairs)), replace=False)
            return [pairs[i] for i in idx]
        return f

    def compositions(self, lib=None, tag="prompting"):
        res = {}
        for name, spec in Dt.COMPOSITES.items():
            items = spec["items"]
            xs = [x for x, _ in items]
            if lib is None:
                steps = [(Dt.CUES[o], self.rel_demos(o)) for o in spec["ops"]]
            else:
                steps = [(self.cue_of[o], lambda w: []) for o in spec["ops"]]
            out = self.chain(xs, steps, lib)
            r = {k: float(np.mean([self.hit(t, acc) for t, (_, acc) in zip(out[k], items)]))
                 for k in ("text", "register", "oracle register")}
            if lib is None:
                rows = []
                for k, (x, _) in enumerate(items):
                    others = [items[j] for j in range(len(items)) if j != k]
                    pick = self.rng.choice(len(others), size=min(5, len(others)), replace=False)
                    rows.append(self.op_frame("qorb", [(others[j][0], others[j][1][0]) for j in pick], x))
                one = self.run(rows)
                r["one pass (prompting the whole composition)"] = float(np.mean(
                    [self.hit(t, acc) for t, (_, acc) in zip(one["top"], items)]))
            r["examples"] = [f"{x} -> {w}" for x, w in zip(xs[:4], out["text_words"][:4])]
            res[name] = r
            say(f"  [{tag}] {name:18s} text {r['text']:.2f}  register {r['register']:.2f}  "
                f"oracle register {r['oracle register']:.2f}")
        return res

    # ------------------------------------------------------------------ 3 and 4. sequences
    def next_demos(self, family):
        """Examples of "next" from OTHER sequences, so the sequence itself is never shown."""
        others = [f for f in Dt.SEQUENCES if f != family]

        def f(w):
            pool = []
            for o in others:
                items, cyc = Dt.SEQUENCES[o]
                pool += [(items[i], Dt.step(o, items[i], 1)) for i in range(len(items)) if Dt.step(o, items[i], 1)]
            idx = self.rng.choice(len(pool), size=5, replace=False)
            return [pool[i] for i in idx]
        return f

    def seq_tasks(self, families, kmax):
        tasks = []
        for fam in families:
            items, _ = Dt.SEQUENCES[fam]
            for k in range(1, kmax + 1):
                starts = [s for s in items if Dt.step(fam, s, k)]
                for s in self.rng.permutation(starts)[:self.a.per_k]:
                    tasks.append((fam, str(s), k, Dt.step(fam, str(s), k)))
        return tasks

    def iterate(self, tasks, lib=None, cue=None, demos=True, text=True):
        """Apply next k times. -> {method: correct [n]}:
            text            the decoded word fed back each step
            register        the late state carried by R into the next slot; no word anywhere after step 1
            oracle register the step's top token, written into the next slot as that word's true state"""
        cue = cue or Dt.NEXT_CUE
        kmax = max(t[2] for t in tasks)
        dfn = {fam: (self.next_demos(fam) if demos else (lambda w: [])) for fam in Dt.SEQUENCES}
        out = {}
        if text:
            cur = [t[1] for t in tasks]
            final = [None] * len(tasks)
            for s in range(1, kmax + 1):
                live = [i for i, t in enumerate(tasks) if t[2] >= s]
                rows = [self.op_frame(cue, dfn[tasks[i][0]](cur[i]), cur[i]) for i in live]
                words = self.decode(rows, lib=lib)
                r = self.run(rows, lib=lib)
                for j, i in enumerate(live):
                    cur[i] = words[j] or "thing"
                    if tasks[i][2] == s:
                        final[i] = r["top"][j]
            out["text"] = np.array([self.hit(t, [x[3]]) for t, x in zip(final, tasks)])
        for mode in ("register", "oracle register"):
            final = [None] * len(tasks)
            carry = {}
            for s in range(1, kmax + 1):
                live = [i for i, t in enumerate(tasks) if t[2] >= s]
                if s == 1:
                    rows = [self.op_frame(cue, dfn[tasks[i][0]](tasks[i][1]), tasks[i][1]) for i in live]
                    r = self.run(rows, read=[self.R[0]], lib=lib)
                else:
                    rows = [self.op_frame(cue, dfn[tasks[i][0]](tasks[i][1]), None) for i in live]
                    if mode == "register":
                        w = [self.to_register(carry[i][None])[0] for i in live]
                    else:
                        w = list(self.word_states([carry[i] for i in live]))
                    r = self.run(rows, writes=w, read=[self.R[0]], lib=lib)
                for j, i in enumerate(live):
                    carry[i] = r["states"][self.R[0]][j] if mode == "register" else \
                        (self.lm.word(r["top"][j]).strip() or "thing")
                    if tasks[i][2] == s:
                        final[i] = r["top"][j]
            out[mode] = np.array([self.hit(t, [x[3]]) for t, x in zip(final, tasks)])
        return out

    def one_pass(self, tasks):
        rows = []
        for fam, s, k, ans in tasks:
            items, _ = Dt.SEQUENCES[fam]
            demos = []
            while len(demos) < 4:
                s2, k2 = str(self.rng.choice(items)), int(self.rng.integers(1, 7))
                a2 = Dt.step(fam, s2, k2)
                if a2 and (s2, k2) != (s, k):
                    demos.append(f"Start: {s2}\nSteps: {k2}\nAnswer: {a2}\n\n")
            rows.append(self.lm.enc("".join(demos) + f"Start: {s}\nSteps: {k}\nAnswer:"))
        r = self.run([(x, None) for x in rows])
        return np.array([self.hit(t, [x[3]]) for t, x in zip(r["top"], tasks)])

    def by_k(self, tasks, hits):
        ks = sorted({t[2] for t in tasks})
        return {str(k): float(np.mean([h for t, h in zip(tasks, hits) if t[2] == k])) for k in ks}

    def sequences(self, text=True):
        """next applied k times, on the sequences R was trained on (for the use-trained R) and on held-out ones."""
        a = self.a
        res = {}
        for split, fams in (("fit families", Dt.SEQ_FIT), ("held-out families", Dt.SEQ_VAL + Dt.SEQ_TEST)):
            tasks = self.seq_tasks(fams, a.kmax)
            it = self.iterate(tasks, text=text)
            ms = {}
            if text:
                ms["one pass (prompting)"] = self.one_pass(tasks)
            ms.update({f"iterated, {k}": v for k, v in it.items()})
            res[split] = {m: self.by_k(tasks, h) for m, h in ms.items()}
            res[split]["tasks"] = len(tasks)
            for m in ms:
                say(f"  [{split}] next x k, {m:26s} " + " ".join(f"k{k}:{v:.2f}" for k, v in res[split][m].items()))
        return res

    def counting(self, prompt=True):
        """How many steps from a to b, on held-out sequences. The loop applies next through the register and stops
            by reading: when the model's top token is b
            latently:   when, among the sequence's own words, b's slot state is the nearest to the register (cosine)
        and reports the count. Against one pass of prompting."""
        a = self.a
        fams = Dt.SEQ_VAL + Dt.SEQ_TEST
        tasks = self.seq_tasks(fams, a.kmax)
        dfn = {fam: self.next_demos(fam) for fam in Dt.SEQUENCES}
        fam_states = {f: (Dt.SEQUENCES[f][0], self.word_states(Dt.SEQUENCES[f][0])) for f in fams}
        count = {"read": [None] * len(tasks), "latent": [None] * len(tasks)}
        reg = {}
        for s in range(1, a.kmax + 3):
            live = list(range(len(tasks)))
            if s == 1:
                rows = [self.op_frame(Dt.NEXT_CUE, dfn[tasks[i][0]](tasks[i][1]), tasks[i][1]) for i in live]
                r = self.run(rows, read=[self.R[0]])
            else:
                rows = [self.op_frame(Dt.NEXT_CUE, dfn[tasks[i][0]](tasks[i][1]), None) for i in live]
                r = self.run(rows, writes=[self.to_register(reg[i][None])[0] for i in live], read=[self.R[0]])
            for j, i in enumerate(live):
                reg[i] = r["states"][self.R[0]][j]
                fam, b = tasks[i][0], tasks[i][3]
                if count["read"][i] is None and self.hit(r["top"][j], [b]):
                    count["read"][i] = s
                if count["latent"][i] is None:
                    words, S = fam_states[fam]
                    v = self.to_register(reg[i][None])[0]
                    cos = S @ v / (np.linalg.norm(S, axis=1) * np.linalg.norm(v) + 1e-9)
                    if words[int(np.argmax(cos))] == b:
                        count["latent"][i] = s
        res = {}
        if prompt:
            rows = []
            for fam, s, k, b in tasks:
                items, _ = Dt.SEQUENCES[fam]
                demos = []
                while len(demos) < 4:
                    s2, k2 = str(self.rng.choice(items)), int(self.rng.integers(1, 7))
                    b2 = Dt.step(fam, s2, k2)
                    if b2 and (s2, k2) != (s, k):
                        demos.append(f"From: {s2}\nTo: {b2}\nSteps: {NUMBER_WORDS[k2]}\n\n")
                rows.append((self.lm.enc("".join(demos) + f"From: {s}\nTo: {b}\nSteps:"), None))
            r = self.run(rows)
            res["one pass (prompting)"] = self.by_k(tasks, [self.hit(t, [NUMBER_WORDS[x[2]]]) for t, x in zip(r["top"], tasks)])
        for how in ("read", "latent"):
            res[f"loop, stop by {'reading' if how == 'read' else 'latent match'}"] = \
                self.by_k(tasks, [c == t[2] for c, t in zip(count[how], tasks)])
            res[f"never stopped ({how})"] = float(np.mean([c is None for c in count[how]]))
        for m, v in res.items():
            if isinstance(v, dict):
                say(f"  count a->b, {m:30s} " + " ".join(f"k{k}:{x:.2f}" for k, x in v.items()))
        return res

    # ------------------------------------------------------------------ compiled next ("plunk")
    def compile_next(self):
        """Compile "next" as a patch: fit on days, months, numbers, ordinals; stop on seasons; score on letters,
        planets, notes. Iterated through text and through the register, no examples in the frame at all."""
        lm, a = self.lm, self.a
        cue = Dt.NEXT_CUE

        def items_of(fams):
            out = []
            for f in fams:
                items, _ = Dt.SEQUENCES[f]
                out += [(f, s, Dt.step(f, s, 1)) for s in items if Dt.step(f, s, 1)]
            return out
        fit, val = items_of(Dt.SEQ_FIT), items_of(Dt.SEQ_VAL)
        sweep = sorted({min(max(int(round(lm.n * x)), self.read + 1), lm.n - 2) for x in (0.57, 0.61, 0.64, 0.68, 0.71)})
        Z = [self.op_frame(cue, [], s) for _, s, _ in fit]
        F = [self.op_frame(cue, self.next_demos(f)(s), s) for f, s, _ in fit]
        tz = self.run(Z, read=sweep)
        tf = self.run(F, read=sweep)
        solved = np.array([self.hit(t, [y]) for t, (_, _, y) in zip(tf["top"], fit)])
        use = np.where(solved)[0] if solved.sum() >= 6 else np.arange(len(fit))
        Zv = [self.op_frame(cue, [], s) for _, s, _ in val]

        def val_hit(l, d):
            r = self.run_delta(Zv, l, d)
            return float(np.mean([self.hit(t, [y]) for t, (_, _, y) in zip(r, val)]))
        scores = {}
        for l in sweep:
            D = tf["states"][l][use] - tz["states"][l][use]
            scores[l] = val_hit(l, np.repeat(D.mean(0, keepdims=True), len(Zv), 0))
        b = max(sweep, key=lambda l: (scores[l], -l))
        ins_z = self.mlp_in(Z, b)
        ins_f = self.mlp_in(F, b)
        Xt, Yt = ins_z[use], (tf["states"][b] - tz["states"][b])[use]
        texts = self.background()
        Xb = np.concatenate([lm.states_all(texts, b), ins_f, self.mlp_in([self.ids("Word:", "\nResult:", s) for _, s, _ in fit], b)])
        out = C.compile_block(lm, b, Xt, Yt, Xb, a.rank, refine=a.refine,
                              val_fn=lambda dW: self.val_patch(Zv, val, {b: dW}), log=say)
        self.next_lib = {b: out["U"] @ out["V"].T}
        kl, agree = C.text_effect(lm, self.next_lib, self.eval_texts)
        rec = dict(block=b, mean_vector_validation_by_block={str(k): v for k, v in scores.items()},
                   fit_items=int(len(use)), refine_step_kept=out["step"], unseen_text_kl=float(np.mean(kl)),
                   unseen_text_top1_unchanged=float(np.mean(agree)))
        say(f"compiled '{cue}' at block {b} ({len(use)} episodes); unseen text KL {rec['unseen_text_kl']:.1e}, "
            f"top token unchanged {rec['unseen_text_top1_unchanged']:.3f}")
        for split, fams in (("fit families", Dt.SEQ_FIT), ("test families", Dt.SEQ_TEST)):
            tasks = self.seq_tasks(fams, a.kmax)
            before = self.iterate(tasks, cue=cue, demos=False)
            rec[split] = {"no patch, text": self.by_k(tasks, before["text"]), "tasks": len(tasks)}
            for n, (tag, R) in enumerate(self.registers.items()):
                self.R = R
                it = self.iterate(tasks, lib=self.next_lib, cue=cue, demos=False, text=(n == 0))
                if n == 0:
                    rec[split]["patch, iterated, text"] = self.by_k(tasks, it["text"])
                    rec[split]["patch, iterated, oracle register"] = self.by_k(tasks, it["oracle register"])
                rec[split][f"patch, iterated, register ({tag})"] = self.by_k(tasks, it["register"])
            for m, v in rec[split].items():
                if isinstance(v, dict):
                    say(f"  [{split}] {m:40s} " + " ".join(f"k{k}:{x:.2f}" for k, x in v.items()))
        self.R = self.registers["ridge"]
        self.res["compiled_next"] = rec

    def val_patch(self, rows, items, lib):
        r = self.run(rows, lib=lib)
        return float(np.mean([self.hit(t, [y]) for t, (_, _, y) in zip(r["top"], items)]))

    @torch.no_grad()
    def run_delta(self, rows, layer, D):
        texts_ids = [ids for ids, _ in rows]
        lm = self.lm
        cur = {}

        def add(m, i, o):
            h = _hs(o).clone()
            h[:, -1] += cur["d"]
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hk = lm.layers[layer].register_forward_hook(add)
        out = np.zeros(len(rows), np.int64)
        try:
            by = {}
            for i, x in enumerate(texts_ids):
                by.setdefault(len(x), []).append(i)
            for part in by.values():
                cur["d"] = torch.as_tensor(D[part], device=lm.dev, dtype=lm.dtype)
                x = torch.tensor([texts_ids[i] for i in part], device=lm.dev)
                h = lm.model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
                out[part] = lm.model.lm_head(h).argmax(-1).cpu().numpy()
        finally:
            hk.remove()
        return out

    @torch.no_grad()
    def mlp_in(self, rows, layer):
        lm, got = self.lm, {}
        hk = lm.layers[layer].mlp.register_forward_pre_hook(lambda m, a: got.__setitem__("x", a[0][:, -1].float().cpu()))
        out = np.zeros((len(rows), lm.d), np.float32)
        try:
            by = {}
            for i, (x, _) in enumerate(rows):
                by.setdefault(len(x), []).append(i)
            for part in by.values():
                lm.model.model(input_ids=torch.tensor([rows[i][0] for i in part], device=lm.dev), use_cache=False)
                out[part] = got["x"].numpy()
        finally:
            hk.remove()
        return out

    def background(self):
        if self.a.texts and os.path.exists(self.a.texts):
            with open(self.a.texts, encoding="utf-8") as f:
                t = json.load(f)
            self.eval_texts = t["eval"]
            return t["wide"]
        cont = lambda ps: [p + g for p, g in zip(ps, self.lm.say(ps, n=self.a.gen_tokens))]
        self.eval_texts = Dt.HELDOUT + cont(Dt.EVAL_PROMPTS)
        return Dt.PROTECT + cont(Dt.WIDE_PROMPTS)


def ridge(X, Y, lam):
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    s = float((Xc ** 2).sum(1).mean())
    W = np.linalg.solve(Xc.T @ Xc + lam * s * np.eye(X.shape[1]), Xc.T @ Yc)
    return W, xm, ym


def report(res):
    L_ = []
    r = res["register"]
    eq = lambda e, k: " ".join(f"{n}:{v[k]:.2f}" for n, v in e.items())
    L_ += ["1. The register (late answer state -> a word's state in a slot at block 8). Test nouns never used in fitting.",
           f"   ridge, fitted on copying only:   copy {r['copy_through_register']:.2f}  "
           f"(true state in slot {r['copy_through_oracle_slot']:.2f}, text {r['copy_as_text']:.2f})",
           f"     behaves like the word (same next token as text) under   register: {eq(r['equivalence'], 'register')}",
           f"                                                          oracle slot: {eq(r['equivalence'], 'oracle_slot')}"]
    if "register trained for use" in res:
        u = res["register trained for use"]
        L_ += [f"   trained for use ({u['episodes']} episodes, kept step {u['step_kept']}):  copy {u['copy_through_register']:.2f}",
               f"     behaves like the word under   register: {eq(u['equivalence'], 'register')}"]
    for tag, blk in res.get("runs", {}).items():
        L_ += ["", f"=== register: {tag} ===", "2. Compositions (final answer right)",
               "   composition          text   register  oracle-register  one pass (prompting)"]
        for n, v in blk["compositions"].items():
            L_.append(f"   {n:20s} {v['text']:.2f}   {v['register']:.2f}      {v['oracle register']:.2f}"
                      f"             {v.get('one pass (prompting the whole composition)', float('nan')):.2f}")
        if "compositions with patches" in blk:
            L_.append("   with compiled patches (bare frames, no examples):")
            for n, v in blk["compositions with patches"].items():
                L_.append(f"   {n:20s} {v['text']:.2f}   {v['register']:.2f}      {v['oracle register']:.2f}")
        for split, sres in blk["sequences"].items():
            L_ += ["", f"3. next applied k times, {split} ({sres['tasks']} tasks)"]
            for m, v in sres.items():
                if isinstance(v, dict):
                    L_.append(f"   {m:30s} " + " ".join(f"k{k}:{x:.2f}" for k, x in v.items()))
        L_ += ["", "4. How many steps from a to b (held-out sequences)"]
        for m, v in blk["counting"].items():
            L_.append(f"   {m:34s} " + (" ".join(f"k{k}:{x:.2f}" for k, x in v.items()) if isinstance(v, dict) else f"{v:.2f}"))
    if "compiled_next" in res:
        cn = res["compiled_next"]
        L_ += ["", f"5. Compiled next ('{Dt.NEXT_CUE}', block {cn['block']}, no examples in the frame); unseen-text KL "
                   f"{cn['unseen_text_kl']:.1e}, top token unchanged {cn['unseen_text_top1_unchanged']:.3f}"]
        for split in ("fit families", "test families"):
            for m, v in cn[split].items():
                if isinstance(v, dict):
                    L_.append(f"   [{split}] {m:40s} " + " ".join(f"k{k}:{x:.2f}" for k, x in v.items()))
    return L_


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--library", help="a library.npz from compiler.py: also run the compositions with its patches")
    ap.add_argument("--texts", help="texts.json from compiler.py (background for the compiled next)")
    ap.add_argument("--vocab", type=int, default=3000, help="words used to fit the register")
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1])
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--per-k", type=int, default=6, help="start words per family and k")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--refine", type=int, default=300)
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--no-compile", action="store_true", help="skip the compiled next")
    ap.add_argument("--use-steps", type=int, default=150, help="steps training the register for use; 0: ridge only")
    ap.add_argument("--use-lr", type=float, default=0.05, help="relative learning rate for that")
    ap.add_argument("--use-copy", type=int, default=400, help="copy episodes in that training")
    ap.add_argument("--use-val", type=int, default=120, help="validation nouns for stopping it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    began = time.time()
    if a.tiny:
        lm = L.tiny()
        a.vocab, a.per_k, a.refine, a.gen_tokens, a.lams = 300, 2, 20, 8, [1e-2]
        a.use_steps, a.use_copy, a.use_val = 6, 20, 10
    else:
        say(f"loading {a.model} ...")
        lm = L.load(a.model, a.revision)
    folder = os.path.dirname(os.path.abspath(a.library)) if a.library else \
        os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + ("_tiny" if a.tiny else ""))
    os.makedirs(folder, exist_ok=True)
    if a.library and not a.texts and os.path.exists(os.path.join(folder, "texts.json")):
        a.texts = os.path.join(folder, "texts.json")
    m = Machine(lm, a, folder)

    def dump():
        with open(os.path.join(folder, "procedures.json"), "w", encoding="utf-8") as f:
            json.dump(dict(m.res, settings=vars(a)), f, indent=1, ensure_ascii=False,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    m.fit_register(); dump()
    if a.use_steps > 0:
        m.train_for_use(); dump()
    for n, (tag, R) in enumerate(m.registers.items()):
        m.R = R
        first = n == 0
        say(f"--- with the register: {tag} ---")
        block = m.res.setdefault("runs", {}).setdefault(tag, {})
        block["compositions"] = m.compositions(tag=f"prompting, {tag}"); dump()
        if a.library:
            lib, info = C.load_library(a.library)
            m.cue_of = dict(zip(info["relations"], info["cues"]))
            block["compositions with patches"] = m.compositions(lib=lib, tag=f"patches, {tag}"); dump()
        block["sequences"] = m.sequences(text=first); dump()
        block["counting"] = m.counting(prompt=first); dump()
    m.R = m.registers["ridge"]
    if not a.no_compile:
        m.compile_next(); dump()
    m.res["minutes"] = round((time.time() - began) / 60, 1)
    dump()
    lines = report(m.res)
    with open(os.path.join(folder, "procedures.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {folder} (procedures.json, procedures.txt)")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
