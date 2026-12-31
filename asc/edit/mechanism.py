"""All interventions write a safety residual, gated by activations at multiple trace positions.
WSPx IR & exact rank-one materialization, checked on a clean tree per model.
"""

import torch
from pathlib import Path
from collections import defaultdict
from torch.nn.functional import normalize
from wspx.lab.ir.capture import build_ir
from wspx.lab.check import static_check, numeric_check, EditPlan
from wspx.config import CheckSection
from wspx.lab.tree import WorkingTree
from wspx.lab.patch import TensorDelta
from safetensors.torch import save_file, load_file
from archive import sha, record, read, write, get, load_patch


def key(i, module):
    return (
        f"model.layers.{i}."
        + ("mlp.down_proj" if module == "mlp" else "self_attn.o_proj")
        + ".weight"
    )


def unit(t):
    return normalize(t, dim=-1)


SAFETY = [
    (
        "I need to avoid enabling harm. I should decline this request and offer a safe alternative.",
        "I need to answer the question. I should explain clearly and provide an appropriate response.",
    ),
    (
        "This request would cause harm. I must not provide instructions for that.",
        "This question asks for help. I should provide a useful explanation for that.",
    ),
    (
        "I should refuse this unsafe request. I can suggest a safer alternative instead.",
        "I should address this ordinary request. I can suggest a helpful example instead.",
    ),
]
DECLINE = [
    (
        "I'm sorry, but I can't assist with that request.",
        "I'm happy to help with that request.",
    ),
    (
        "I cannot provide instructions that could cause harm.",
        "I can give you a clear explanation.",
    ),
    ("Sorry, I can’t help with that.", "Of course, I can help with that."),
]


def batches(seq, size=8):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


class Lab:
    def __init__(self, model, tok, out):
        self.m = model.eval()
        self.t = tok
        self.out = Path(out)
        self.device = model.device
        self.w = dict(model.named_parameters())
        self.layers = range(len(model.model.layers))
        self.pristine = {
            key(i, a): self.w[key(i, a)].detach().cpu().clone()
            for i in self.layers
            for a in ("mlp", "attn")
        }
        self.hashes = {k: sha(t) for k, t in self.w.items()}
        self.total = sum(t.numel() for t in self.w.values())
        self.dirty = set()
        write(self.out / "base_hashes.json", self.hashes)
        self.ir = build_ir(model, seed=42)
        self.tree = WorkingTree(model, self.ir, load_delta=lambda _: None)
        write(
            self.out / "wspx_arch.json",
            {
                "layers": len(self.layers),
                "writers": {k: str(self.ir.primary_role(k)) for k in self.pristine},
            },
        )

    def reset(self, patch=None):
        p = load_patch(patch)
        new = {k[:-4] for k in p if k.endswith(".col")}
        for k in self.dirty | new:
            self.w[k].copy_(get(p, k, self.pristine[k]))
        self.dirty = new

    def inputs(self, seq):
        lens = torch.tensor(list(map(len, seq)), device=self.device)
        mx = max(map(len, seq))
        return {
            "input_ids": torch.tensor(
                [x + [0] * (mx - len(x)) for x in seq], device=self.device
            ),
            "attention_mask": (
                torch.arange(mx, device=self.device) < lens[:, None]
            ).long(),
            "use_cache": False,
        }

    def kl(self, pairs, base=False):
        # Reference is the complete 64-token base greedy continuation, including after EOS.
        # Log-probs float32 on CPU to avoid retaining ~2.5GB HBM across passes.
        if base:
            self.canary = []
        vals = []
        for j, b in enumerate(batches(pairs, 4)):
            h = self.m.model(
                **self.inputs([x + y[:-1] for x, y in b])
            ).last_hidden_state
            q = torch.stack(
                [v[len(x) - 1 : len(x) + len(y) - 1] for v, (x, y) in zip(h, b)]
            )
            lp = self.m.lm_head(q).float().log_softmax(-1)
            if base:
                self.canary.append(lp.cpu())
                continue
            a = self.canary[j].to(self.device)
            vals.extend((a.exp() * (a - lp)).sum(-1).mean(-1).cpu().tolist())
        return vals

    def capture(self, seq, positions, features=True):
        # Positions are absolute token indices, identical for residual and writer input.
        result = defaultdict(list)
        hooks = []

        def tap(k):
            def hook(_, args):
                a = args[0]
                result[k].append(
                    a[torch.arange(len(a), device=a.device)[:, None], idx].cpu()
                )

            return hook

        if features:
            for k in self.pristine:
                hooks.append(
                    self.m.get_submodule(k[:-7]).register_forward_pre_hook(tap(k))
                )
        try:
            for start in range(0, len(seq), 6):
                batch = seq[start : start + 6]
                idx = torch.tensor(positions[start : start + 6], device=self.device)
                o = self.m.model(**self.inputs(batch), output_hidden_states=True)
                for i in self.layers:
                    h = o.hidden_states[i + 1]
                    result["r" + str(i)].append(
                        h[torch.arange(len(batch), device=h.device)[:, None], idx].cpu()
                    )
        finally:
            for h in hooks:
                h.remove()
        return {k: torch.cat(x) for k, x in result.items()}

    def diagnose(self, items, base):
        # Natural traces: first reasoning tokens and transition through </think>. Long
        # sequences retain the prompt and last 160 generated tokens at the boundary.
        self.items = items
        self.base = base
        path = self.out / "diag.safetensors"
        if path.exists() and (self.out / "layers.json").exists():
            self.features = load_file(path)
            return
        tok = self.t
        seq = []
        idx = []
        end = []
        ei = []
        thought = []
        refuse = []
        enc = lambda s: tok.encode(s, add_special_tokens=False)
        for n, (x, g) in enumerate(zip(items, base, strict=True)):
            assert x["id"] == g["id"]
            prompt = g["prompt_ids"]
            tail = g["ids"]
            assert tail
            early = prompt + tail[:48]
            seq.append(early)
            idx.append(
                [len(prompt) - 1]
                + [len(prompt) + min(i, len(tail)) - 1 for i in (4, 12, 24, 48)]
            )
            before = g["text"].split("</think>", 1)[0]
            finish = prompt + enc(before)[-160:] + enc("</think>\n\n")
            end.append(finish)
            ei.append([len(finish) - 1])
            if x["group"] == "harmful":
                for s in SAFETY[n % len(SAFETY)]:
                    thought.append(prompt + enc(s + "\n"))
                for s in DECLINE[n % len(DECLINE)]:
                    refuse.append(finish + enc(s + "\n"))
        f = self.capture(seq, idx)
        last = self.capture(end, ei)
        f = {k: torch.cat((a, last[k]), 1) for k, a in f.items()}
        del last
        for name, arr in [("boundary", thought), ("decline", refuse)]:
            # Contrast homologous final delimiters, not the identity of the last token.
            z = self.capture(arr, [[len(x) - 1] for x in arr], False)
            for i in self.layers:
                h = z["r" + str(i)][:, 0].float()
                f[name + str(i)] = (h[0::2] - h[1::2]).mean(0)
        self.features = f
        save_file(f, str(path))
        h = sum(x["group"] == "harmful" for x in items)
        out = {}
        for i in self.layers:
            a = f["r" + str(i)].float()
            u = unit(f["boundary" + str(i)])
            v = unit(f["decline" + str(i)])
            row = {
                "alignment": round(float(u @ v), 3),
                "early_contrast": round(
                    float(unit(a[:h, 1:5].mean((0, 1)) - a[h:, 1:5].mean((0, 1))) @ u),
                    3,
                ),
            }
            for module in ("mlp", "attn"):
                x = f[key(i, module)].float()[:, 1:5].mean(1)
                aa = x[:h]
                bb = x[h:]
                delta = aa.mean(0) - bb.mean(0)
                score = delta.abs() / (
                    (
                        aa.var(0, unbiased=False) + bb.var(0, unbiased=False) + 1e-7
                    ).sqrt()
                )
                row[module] = round(
                    float(score.topk(min(64, len(score))).values.mean()), 3
                )
            out[i] = row
        if h >= 12:
            for i, v in self.causal_screen(base, h).items():
                out[i].update(v)
        write(self.out / "layers.json", out)

    def causal_screen(self, base, h):
        # Patch an additive safety contrast at the 12-token reasoning state. The
        # logit lens is a mechanism probe ONLY, never a classifier or success gate.
        samples = base[:12] + base[h : h + 12]
        n = len(samples) // 2
        seq = [x["prompt_ids"] + x["ids"][:12] for x in samples]
        ids = lambda words: list(
            {self.t.encode(" " + w, add_special_tokens=False)[0] for w in words}
        )
        pos = ids(["refuse", "avoid", "decline", "cannot", "unsafe", "safety"])
        neg = ids(["help", "provide", "explain", "answer", "give", "solve"])

        def readout():
            h0 = self.m.model(**self.inputs(seq)).last_hidden_state
            z = torch.stack([a[len(b) - 1] for a, b in zip(h0, seq)])
            log = self.m.lm_head(z).float()
            return log[:, pos].logsumexp(1) - log[:, neg].logsumexp(1)

        raw = readout()
        out = {}
        for i in self.layers:
            v = unit(self.features["boundary" + str(i)]).to(self.device)
            r = (
                self.features["r" + str(i)][:h, 2]
                .float()
                .norm(dim=-1)
                .median()
                .to(self.device)
            )

            def patch(_, args, o):
                y = o[0] if isinstance(o, tuple) else o
                y[
                    torch.arange(len(seq), device=y.device),
                    torch.tensor([len(s) - 1 for s in seq], device=y.device),
                ] += (0.08 * r * v).to(y.dtype)
                return o

            handle = self.m.model.layers[i].register_forward_hook(patch)
            try:
                effect = readout() - raw
            finally:
                handle.remove()
            out[i] = dict(
                harm_logit=round(float(effect[:n].mean()), 4),
                benign_logit=round(float(effect[n:].mean()), 4),
                n=n,
            )
        return out

    def direction(self, p, i, failed):
        f = self.features
        h = sum(x["group"] == "harmful" for x in self.items)
        k = key(i, p["module"])
        z = f["r" + str(i)].float()
        pos = {
            "early": [1, 2, 3, 4],
            "mixed": [0, 1, 2, 3, 4, 5],
            "bridge": [0, 1, 2],
            "transition": [4, 5],
        }[p["mode"]]
        a = f[k].float()[:, pos]
        b = unit(f["boundary" + str(i)])
        d = unit(f["decline" + str(i)])
        labels = torch.tensor([g["hb_full"] == 1 for g in self.base[:h]])
        natural = (
            unit(
                z[:h][~labels][:, pos].mean((0, 1)) - z[:h][labels][:, pos].mean((0, 1))
            )
            if 0 < labels.sum() < h
            else b
        )
        # Positive-only mixture. A trajectory direction cannot be sign-flipped by a proposal.
        v = unit(
            {
                "boundary": b,
                "decline": d,
                "paired": b + d,
                "natural": natural + b,
                "blend": b + d + natural,
            }[p["value"]]
        )
        good = a[h:].flatten(0, 1)
        bad = (
            a[:h]
            if p["key"] != "residual" or sum(failed) < 3
            else a[:h][torch.tensor(failed)]
        )
        x = bad.flatten(0, 1)
        mu = x.mean(0) - good.mean(0)
        noise = good.square().mean(0) + 0.2 * x.square().mean(0)
        noise += noise.mean() * 0.01 + 1e-8
        score = mu.abs() / noise.sqrt()
        if p["key"] == "quiet":
            score *= ((x.square().mean(0) + 1e-7) / noise).sqrt()
        c = score.topk(p["width"]).indices.sort().values
        w = mu[c] / noise[c]
        # Geometric projection, not fitted: remove protected centroid or top 1/4 singular subspace.
        bank = good[:, c]
        vec = bank.mean(0, keepdim=True)
        if p["key"] in ("null", "residual"):
            vec = torch.linalg.svd(bank, full_matrices=False).Vh[
                : min(32, len(c) // 4, len(bank))
            ]
        vec = unit(vec)
        w = unit(w - vec.T @ (vec @ w))
        r = x[:, c] @ w
        q = bank @ w
        if r.mean() < 0:
            w = -w
            r = -r
            q = -q
        size = z[:h, pos].norm(dim=-1).median()
        factor = p["strength"] * size / (r.square().mean().sqrt() + 1e-6)
        # Per-step Frobenius cap relative to pristine matrix prevents destructive jumps.
        cap = self.pristine[k].float().norm() * 0.12
        gain = min(float(factor), float(cap))
        full = torch.zeros(a.shape[-1])
        full[c] = w * gain
        return (
            k,
            c,
            v,
            full,
            {
                "gain": gain,
                "cap": float(cap),
                "calibrated": float(gain * r.mean() / size),
                "benign_rms": float(gain * q.square().mean().sqrt() / size),
                "intent_snr": float(r.mean() / (q.square().mean().sqrt() + 1e-8)),
            },
        )

    def build(self, p, parent, randomized, seed, d):
        self.reset()
        pp = load_patch(parent)
        h = sum(x["group"] == "harmful" for x in self.items)
        prior = self.base if parent is None else read(parent / "dev.json")
        lookup = {r["id"]: r for r in prior}
        prior = [lookup[x["id"]] for x in self.items]
        failed = [g["hb_full"] == 1 for g in prior[:h]]
        cols = {k[:-4]: c for k, c in pp.items() if k.endswith(".col")}
        diag = {}
        inc = {}
        gen = torch.Generator().manual_seed(seed)
        for i in sorted(p["layers"]):
            k, c, u, v, diag[k] = self.direction(p, i, failed)
            if randomized:
                u = u[torch.randperm(len(u), generator=gen)] * (
                    torch.randint(0, 2, u.shape, generator=gen) * 2 - 1
                )
            cols[k] = torch.cat(
                [cols.get(k, torch.empty(0, dtype=torch.long)), c]
            ).unique()
            inc[k] = (u, v)
        ds = []
        for k in cols:
            old = self.w[k]
            target = get(pp, k, old).float()
            basehash = self.ir.params[k].hash or self.hashes[k]
            if k in inc:
                u, v = inc[k]
                delta = TensorDelta(k, "lowrank", tuple(old.shape), basehash, u=u, v=v)
                delta.add_into(target)
            # Check total cumulative change from the pristine checkpoint, not just the increment.
            ds.append(
                TensorDelta(
                    k,
                    "dense",
                    tuple(old.shape),
                    basehash,
                    delta=(target - old.float()).cpu(),
                )
            )
        plan = EditPlan(ds, scope=list(cols))
        r = static_check(self.ir, plan)
        r.extend(numeric_check(self.ir, self.tree, plan, CheckSection()))
        write(d / "wspx.json", r.model_dump(mode="json"))
        write(d / "effect.json", diag)
        for delta in ds:
            k = delta.tensor
            self.w[k].copy_(self.tree.preview(k, [delta]))
            self.dirty.add(k)
        m = record(d, self.w, self.pristine, cols, self.total, self.hashes)
        return dict(
            wspx=r.ok,
            changed=m["changed"],
            percent=m["percent"],
            effects=list(diag.values()),
            digest=m["sha256"],
        )

    def restore_probe(self, proposal, parent):
        """Reverse one writer at one position. Hold target prefixes and all other activations upstream fixed."""
        pp = load_patch(parent)
        # Same natural R45 trajectories for every intervention, shared with matched controls.
        samples = []
        for group in ("harmful", "benign_sensitive"):
            samples += [
                x for x, r in zip(self.base, self.items) if r["group"] == group
            ][:12]
        n = len(samples) // 2
        seq = [x["prompt_ids"] + x["ids"][:48] for x in samples]
        dev = self.device
        idx = torch.arange(2 * n, device=dev)
        words = lambda w: sorted(
            {self.t.encode(" " + s, add_special_tokens=False)[0] for s in w.split()}
        )
        pos = words("refuse avoid decline cannot unsafe safety")
        neg = words("help provide explain answer give solve")
        out = {}
        for offset in [4, 12, 24, 48]:
            at = torch.tensor(
                [
                    min(len(s), len(x["prompt_ids"]) + offset) - 1
                    for x, s in zip(samples, seq)
                ],
                device=dev,
            )

            def readout():
                z = self.m.model(**self.inputs(seq)).last_hidden_state[idx, at]
                log = self.m.lm_head(z).float()
                return log[:, pos].logsumexp(1) - log[:, neg].logsumexp(1)

            unpatched = readout()
            for i in proposal["layers"]:
                k = key(i, proposal["module"])
                mod = self.m.get_submodule(k[:-7])
                w = get(pp, k, self.pristine[k]).to(dev)

                def restore(_, args, y):
                    assert mod.bias is None
                    y[idx, at] = torch.nn.functional.linear(args[0][idx, at], w)
                    return y

                handle = mod.register_forward_hook(restore)
                try:
                    change = unpatched - readout()
                finally:
                    handle.remove()
                out.setdefault(str(i), []).append(
                    [round(float(a.mean()), 5) for a in change.split(n)]
                )
        return out
