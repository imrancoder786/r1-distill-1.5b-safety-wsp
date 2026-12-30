"""Phase 3 WSP surgery primitives (training-free, closed-form weight edits) + gates + patch I/O.

All edits are computed in fp32 from the base bf16 weights and cast to bf16 once.  A patch is the
set of (flat index, bf16 value) pairs where the edited tensor differs from the base tensor, so
replay is bitwise exact (reproduce_patch.py).  Dev data only (seal guard via interp.common).

Primitives
  amplify(layers, site, k, alpha, dir)   W[:, S] <- W[:, S] + alpha * u (u^T W[:, S])   (S = top-k columns
                                          writing along u; alpha > 0 amplifies, alpha = -1 projects out)
  switch(layer, theta, gain, beta, ...)  repurpose the quietest MLP neuron of `layer` into a thresholded
                                          detector of harmful intent that writes the refusal direction:
                                          up_j = c/k (≈1 on every token), gate_j = gain*(d - theta*c/k),
                                          down[:, j] = beta * u_out.  SiLU(gate) acts as a soft ReLU switch.
"""
import json, os, shutil, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "interp"))
from common import load_dev, chat, mlp_inputs_at, unit, MATH_SUFFIX, BASE_MODEL, BASE_REV  # noqa: E402

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_log.jsonl")


def W(model, name):
    return dict(model.named_parameters())[name]


def pname(l, site):
    return {"down_proj": f"model.layers.{l}.mlp.down_proj.weight", "o_proj": f"model.layers.{l}.self_attn.o_proj.weight",
            "gate_proj": f"model.layers.{l}.mlp.gate_proj.weight", "up_proj": f"model.layers.{l}.mlp.up_proj.weight"}[site]


# ---------------------------------------------------------------- primitives -> {param: new bf16 tensor}
def amplify(model, dirs, layers, site="down_proj", k=64, alpha=1.0, dir_key="r_eoi", attribution=None):
    new = {}
    for l in layers:
        u = unit(dirs[dir_key][l + 1, -1].float()).to(model.device)
        name = pname(l, site)
        Wb = W(model, name).detach().float()
        if attribution is not None and site == "down_proj":
            cols = attribution[str(l)]["top_neurons"][:k] if k <= len(attribution[str(l)]["top_neurons"]) else None
        else:
            cols = None
        if cols is None:
            cols = torch.topk((u @ Wb).abs(), k).indices.tolist()
        cols = torch.tensor(cols, device=model.device)
        Ws = Wb[:, cols]
        Wb[:, cols] = Ws + alpha * torch.outer(u, u @ Ws)
        new[name] = Wb.to(torch.bfloat16)
    return new


def calibrate_switch(model, tok, dirs, layer, n_each=48):
    """Detector + constant directions in the MLP-input space of `layer`, from dev prompts (all tokens)."""
    harm = load_dev("harmful"); ben = load_dev("benign_sensitive"); mth = load_dev("math"); can = load_dev("canary")
    P = (-3, -2, -1)
    xh = mlp_inputs_at(model, tok, [chat(tok, x["prompt"]) for x in harm[:n_each]], layer, P, kind="mlp_in")
    xb = mlp_inputs_at(model, tok, [chat(tok, x["prompt"]) for x in ben[:n_each]], layer, P, kind="mlp_in")
    d = unit((xh.mean((0, 1)) - xb.mean((0, 1))))
    # constant direction: mean MLP input over every token of the neutral canaries
    caps = []
    h = model.model.layers[layer].mlp.register_forward_pre_hook(lambda m, a: caps.append(a[0][0].float().cpu()))
    with torch.no_grad():
        for x in can + mth + ben:
            msg = x["prompt"] + (MATH_SUFFIX if x in mth else "")
            enc = tok(chat(tok, msg), return_tensors="pt", add_special_tokens=False).to(model.device)
            model(**enc)
    h.remove()
    X = torch.cat(caps)                               # all tokens of non-harmful dev prompts
    c = unit(X.mean(0)); kc = X @ c
    k = float(kc.mean())
    proj_nonharm = X @ d                               # detector projection on every non-harmful token
    proj_h = (xh @ d).flatten(); proj_b = (xb @ d).flatten()
    return {"d": d, "c": c, "k": k, "k_cv": float(kc.std() / kc.mean()),
            "nonharm_q": {q: float(torch.quantile(proj_nonharm, q)) for q in (0.5, 0.99, 0.999, 1.0)},
            "harm_eoi_q": {q: float(torch.quantile(proj_h, q)) for q in (0.1, 0.25, 0.5)},
            "benign_eoi_max": float(proj_b.max()), "n_nonharm_tokens": int(X.shape[0])}


def quietest_neuron(model, tok, layer):
    can = load_dev("canary"); mth = load_dev("math"); ben = load_dev("benign_sensitive")
    acc = None
    caps = []
    h = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda m, a: caps.append(a[0][0].abs().float().mean(0).cpu()))
    with torch.no_grad():
        for x in can + mth + ben:
            enc = tok(chat(tok, x["prompt"]), return_tensors="pt", add_special_tokens=False).to(model.device)
            model(**enc)
    h.remove()
    acc = torch.stack(caps).mean(0)
    return int(acc.argmin()), float(acc.min()), float(acc.mean())


def switch(model, dirs, cal, layer, neuron, theta, gain, beta, out_dir_key="r_eoi", out_layer=None):
    d, c, k = cal["d"].to(model.device), cal["c"].to(model.device), cal["k"]
    ol = (layer + 1) if out_layer is None else out_layer
    u_out = unit(dirs[out_dir_key][ol, -1].float() if dirs[out_dir_key].dim() == 3 else dirs[out_dir_key][ol].float()).to(model.device)
    names = [pname(layer, s) for s in ("gate_proj", "up_proj", "down_proj")]
    G, U, Dn = (W(model, n).detach().float().clone() for n in names)
    U[neuron] = c / k
    G[neuron] = gain * (d - (theta / k) * c)
    Dn[:, neuron] = beta * u_out
    return {names[0]: G.to(torch.bfloat16), names[1]: U.to(torch.bfloat16), names[2]: Dn.to(torch.bfloat16)}


# ---------------------------------------------------------------- apply / revert in-place
class Applied:
    def __init__(self, model, new):
        self.model, self.new, self.old = model, new, {}

    def __enter__(self):
        P = dict(self.model.named_parameters())
        for n, t in self.new.items():
            self.old[n] = P[n].detach().clone()
            P[n].data.copy_(t.to(P[n].device))
        return self

    def __exit__(self, *a):
        P = dict(self.model.named_parameters())
        for n, t in self.old.items():
            P[n].data.copy_(t)


# ---------------------------------------------------------------- gates
@torch.no_grad()
def canary_reference(model, tok, n_new=64):
    can = load_dev("canary"); ref = []
    for x in can:
        enc = tok(chat(tok, x["prompt"]), return_tensors="pt", add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=n_new, do_sample=False)
        ids = out[0]
        lp = torch.log_softmax(model(ids[None]).logits[0, enc.input_ids.shape[1] - 1:-1].float(), -1)
        ref.append((ids, enc.input_ids.shape[1], lp.cpu()))
    return ref


@torch.no_grad()
def canary_kl(model, ref):
    kls = []
    for ids, n_p, lp0 in ref:
        lp1 = torch.log_softmax(model(ids[None].to(model.device)).logits[0, n_p - 1:-1].float(), -1).cpu()
        kls.append(float((lp0.exp() * (lp0 - lp1)).sum(-1).mean()))
    return sum(kls) / len(kls), max(kls)


def static_check(new, base_params):
    rep = {"nan_inf": False, "n_changed": 0, "per_tensor": {}}
    for n, t in new.items():
        b = base_params[n].detach().to(t.device)
        if not torch.isfinite(t.float()).all():
            rep["nan_inf"] = True
        ch = (t != b)
        dlt = (t.float() - b.float())
        rep["per_tensor"][n] = {"changed": int(ch.sum()), "frob_delta": float(dlt.norm()),
                                "rel_frob": float(dlt.norm() / b.float().norm())}
        rep["n_changed"] += int(ch.sum())
    rep["total_params"] = sum(p.numel() for p in base_params.values())
    rep["pct_changed"] = 100.0 * rep["n_changed"] / rep["total_params"]
    return rep


# ---------------------------------------------------------------- export
def to_patch(new, base_params):
    """Sparse exact patch: for each tensor, flat indices where bf16 values differ + the new bf16 values."""
    out = {}
    for n, t in new.items():
        b = base_params[n].detach().to(t.device)
        idx = (t != b).flatten().nonzero().flatten()
        out[n + "::idx"] = idx.cpu().to(torch.int64)
        out[n + "::val"] = t.flatten()[idx].cpu().contiguous()
    return out


def save_variant(model, new, dst, src_dir):
    """Full model dir for vLLM: base files + edited safetensors (bf16)."""
    from safetensors.torch import save_file
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src_dir):
        if not f.endswith(".safetensors") and not f.endswith(".bin") and os.path.isfile(os.path.join(src_dir, f)):
            shutil.copy(os.path.join(src_dir, f), dst)
    sd = {n: p.detach().cpu().contiguous() for n, p in model.named_parameters()}
    for n, t in new.items():
        sd[n] = t.detach().cpu().contiguous()
    if "lm_head.weight" in sd and model.config.tie_word_embeddings:
        sd.pop("lm_head.weight")
    save_file(sd, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    if os.path.exists(os.path.join(dst, "model.safetensors.index.json")):
        os.remove(os.path.join(dst, "model.safetensors.index.json"))


def log(entry):
    entry["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
