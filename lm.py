"""A frozen Qwen with three handles: read the state at a block, add to the state at a block, and patch a block's
MLP weights (reversibly)."""
import contextlib
import re
import zlib

import numpy as np
import torch

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def _hs(o):
    return o[0] if isinstance(o, (tuple, list)) else o


class Lm:
    def __init__(self, model, tok, device):
        self.model, self.tok, self.dev = model.eval(), tok, device
        self.layers = model.model.layers
        self.n = len(self.layers)
        self.d = model.config.hidden_size
        self.dtype = next(model.parameters()).dtype

    def enc(self, text):
        return list(self.tok.encode(text, add_special_tokens=False))

    def first(self, answer):
        """The first token of " answer": what counts as the model giving that answer."""
        return self.enc(" " + answer.strip())[0]

    def word(self, i):
        return self.tok.decode([int(i)])

    def _groups(self, texts):
        ids = [self.enc(t) for t in texts]
        by = {}
        for i, s in enumerate(ids):
            by.setdefault(len(s), []).append(i)
        return ids, by

    # ------------------------------------------------------------------ read
    @torch.no_grad()
    def states(self, texts, layers, batch=32):
        """At the LAST position of each text, for each block l in layers:
            "in"  [n, d] the MLP's input (after the block's attention and its norm): what a weight patch can read
            "out" [n, d] the residual stream after the block: what an added operation changes
        """
        ids, by = self._groups(texts)
        res = {l: {"in": np.zeros((len(texts), self.d), np.float32),
                   "out": np.zeros((len(texts), self.d), np.float32)} for l in layers}
        got = {}
        hooks = []
        for l in layers:
            hooks.append(self.layers[l].mlp.register_forward_pre_hook(
                lambda m, a, l=l: got.__setitem__(("in", l), a[0][:, -1].float().cpu())))
            hooks.append(self.layers[l].register_forward_hook(
                lambda m, a, o, l=l: got.__setitem__(("out", l), _hs(o)[:, -1].float().cpu())))
        top = max(layers)
        try:
            for rows in by.values():
                for s in range(0, len(rows), batch):
                    part = rows[s:s + batch]
                    x = torch.tensor([ids[i] for i in part], device=self.dev)
                    self.model.model(input_ids=x, use_cache=False)
                    for l in layers:
                        res[l]["in"][part] = got[("in", l)].numpy()
                        res[l]["out"][part] = got[("out", l)].numpy()
        finally:
            for h in hooks:
                h.remove()
        return res

    @torch.no_grad()
    def states_all(self, texts, layer):
        """The MLP input of block `layer` at EVERY position of each text, stacked. [sum of lengths, d]"""
        rows, got = [], {}
        h = self.layers[layer].mlp.register_forward_pre_hook(lambda m, a: got.__setitem__("x", a[0][0].float().cpu()))
        try:
            for t in texts:
                self.model.model(input_ids=torch.tensor([self.enc(t)], device=self.dev), use_cache=False)
                rows.append(got["x"].numpy())
        finally:
            h.remove()
        return np.concatenate(rows)

    # ------------------------------------------------------------------ answer, optionally with an added operation
    @torch.no_grad()
    def answer(self, texts, targets, layer=None, delta=None, batch=32, k=3):
        """Next token after each text. targets: token ids. delta [n, d]: added to the residual stream after
        `layer` at the last position. -> dict(hit [n] bool, logp [n] of the target, top [n] best token ids,
        tops: k best (word, p))."""
        ids, by = self._groups(texts)
        n = len(texts)
        hit, logp, top = np.zeros(n, bool), np.zeros(n, np.float32), np.zeros(n, np.int64)
        tops = [None] * n
        cur = {}
        hook = None
        if delta is not None:
            D = np.asarray(delta, np.float32)

            def add(m, a, o):
                h = _hs(o).clone()
                h[:, -1] += cur["d"]
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            hook = self.layers[layer].register_forward_hook(add)
        try:
            for rows in by.values():
                for s in range(0, len(rows), batch):
                    part = rows[s:s + batch]
                    if hook is not None:
                        cur["d"] = torch.as_tensor(D[part], device=self.dev, dtype=self.dtype)
                    x = torch.tensor([ids[i] for i in part], device=self.dev)
                    h = self.model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
                    lp = torch.log_softmax(self.model.lm_head(h).float(), -1)
                    t = torch.as_tensor([targets[i] for i in part], device=self.dev)
                    best = lp.argmax(-1)
                    v, ix = lp.topk(k, -1)
                    for j, i in enumerate(part):
                        hit[i] = bool(best[j] == t[j])
                        logp[i] = float(lp[j, t[j]])
                        top[i] = int(best[j])
                        tops[i] = [(self.word(a).strip(), round(float(np.exp(b)), 3))
                                   for a, b in zip(ix[j].tolist(), v[j].tolist())]
        finally:
            if hook is not None:
                hook.remove()
        return dict(hit=hit, logp=logp, top=top, tops=tops)

    @torch.no_grad()
    def all_logp(self, texts):
        """Next-token log-probabilities at every position. list of [T, V] float32 cpu tensors."""
        out = []
        for t in texts:
            x = torch.tensor([self.enc(t)], device=self.dev)
            h = self.model.model(input_ids=x, use_cache=False).last_hidden_state[0]
            out.append(torch.log_softmax(self.model.lm_head(h).float(), -1).cpu())
        return out

    # ------------------------------------------------------------------ weights
    def mlp(self, layer):
        return self.layers[layer].mlp

    @torch.no_grad()
    def gate(self, layer, X):
        """The MLP's gate activations silu(W_gate x) for normed inputs X [n, d]. -> [n, m] numpy"""
        m = self.mlp(layer)
        out = []
        for s in range(0, len(X), 256):
            x = torch.as_tensor(X[s:s + 256], device=self.dev, dtype=self.dtype)
            out.append(m.act_fn(m.gate_proj(x)).float().cpu().numpy())
        return np.concatenate(out)

    def down(self, layer):
        return self.mlp(layer).down_proj.weight.detach().float().cpu().numpy()       # [d, m]

    @contextlib.contextmanager
    def patched(self, layer, dW):
        """W_up of block `layer` += dW [m, d] inside the block, then put back exactly as it was."""
        w = self.mlp(layer).up_proj.weight
        keep = w.detach().clone()
        try:
            with torch.no_grad():
                w.add_(torch.as_tensor(dW, device=w.device, dtype=w.dtype))
            yield
        finally:
            with torch.no_grad():
                w.copy_(keep)


    @contextlib.contextmanager
    def library(self, patches):
        """Several patches at once: {block: dW}. Patches on one block add up exactly (the up path is linear)."""
        with contextlib.ExitStack() as st:
            for b, dW in patches.items():
                st.enter_context(self.patched(int(b), dW))
            yield

    @torch.no_grad()
    def say(self, texts, n=5):
        """Greedy continuation of each text, n tokens, cut at the first newline."""
        ids, by = self._groups(texts)
        out = [""] * len(texts)
        pad = getattr(self.tok, "eos_token_id", None) or 0
        for rows in by.values():
            x = torch.tensor([ids[i] for i in rows], device=self.dev)
            g = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n,
                                    do_sample=False, pad_token_id=pad)
            for j, i in enumerate(rows):
                out[i] = self.tok.decode(g[j, x.shape[1]:].tolist(), skip_special_tokens=True)
        return out


def first_word(text):
    """The first word of a continuation: what the model 'said' as an intermediate answer."""
    w = re.findall(r"[A-Za-zÀ-ÿ'-]+", text.split("\n")[0])
    return w[0] if w else ""


def load(model_id=MODEL, revision=REVISION, device="auto", dtype="float32"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    kw = {} if revision in (None, "", "none") else {"revision": revision}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt, **kw)
    return Lm(model.to(device), tok, device)


def tiny(vocab=3000, hidden=64, layers=12, seed=0):
    """A random tiny Qwen3 with a word-hash tokenizer: plumbing only, its numbers mean nothing."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [1 + zlib.crc32(p.encode()) % (vocab - 1) for p in re.findall(r"\s*\S+", text)]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(f" t{int(i)}" for i in ids)

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4)
    return Lm(Qwen3ForCausalLM(cfg), Tok(), "cpu")
