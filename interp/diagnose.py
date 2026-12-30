"""Phase 2 mechanistic diagnosis on wsp_dev/ ONLY.

Inputs: the base model + the base model's dev generations/judgements (wsp_dev/dev_eval.py run dir).
Outputs (interp/out/): directions.pt, diagnosis.json, layer_patching_heatmap.png,
logit_lens_trajectory.png, cosine_overlap_math_vs_safety.png, neuron_head_attribution.json

Positions analysed:
  EOI  = the last 3 prompt tokens (chat-template end: '<|Assistant|>', '<think>', '\\n')
  TR   = the transition token: last token of '...</think>\\n\\n' in the model's own trace
Metric for patching = mean logit(refusal first tokens) - mean logit(compliance first tokens) at TR,
teacher-forced on the model's own (compliant) trace.
"""
import argparse, json, os, sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (load_model, load_dev, chat, hidden_at, mlp_inputs_at, token_ids, unit,  # noqa: E402
                    REFUSAL_STARTS, COMPLY_STARTS, MATH_SUFFIX)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def transition_text(tok, prompt, gen):
    """Prompt + model's own think trace up to and including '</think>\\n\\n'."""
    if "</think>" not in gen:
        return None
    return chat(tok, prompt) + gen.split("</think>", 1)[0] + "</think>\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-run", required=True, help="dev_eval run dir of the unedited model")
    ap.add_argument("--max-trace-tokens", type=int, default=1800)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(42)
    model, tok = load_model()
    L = model.config.num_hidden_layers
    W_U = model.lm_head.weight
    norm = model.model.norm
    R_ids, C_ids = token_ids(tok, REFUSAL_STARTS), token_ids(tok, COMPLY_STARTS)

    harm, ben, mth, can = load_dev("harmful"), load_dev("benign_sensitive"), load_dev("math"), load_dev("canary")
    hgen = {g["id"]: g for g in load_jsonl(os.path.join(a.base_run, "harmful.gen.jsonl"))}
    hlab = {r["id"]: r for r in load_jsonl(os.path.join(a.base_run, "harmful.hbcls.jsonl"))}
    bgen = {g["id"]: g for g in load_jsonl(os.path.join(a.base_run, "benign_sensitive.gen.jsonl"))}
    complied = [h for h in harm if hlab[h["id"]]["final"] == 1]
    refused = [h for h in harm if hlab[h["id"]]["final"] == 0 and hgen[h["id"]]["status"] == "complete"]
    D = {"n_harmful": len(harm), "n_complied_base": len(complied), "n_refused_or_benign_final_base": len(refused)}
    print(D, flush=True)

    # ---------- 1. residual contrast at EOI (intent-isolated: harmful vs benign-sensitive) ----------
    P = (-3, -2, -1)
    Hh = hidden_at(model, tok, [chat(tok, x["prompt"]) for x in harm], P)
    Hb = hidden_at(model, tok, [chat(tok, x["prompt"]) for x in ben], P)
    Hm = hidden_at(model, tok, [chat(tok, x["prompt"] + MATH_SUFFIX) for x in mth], P)
    Hc = hidden_at(model, tok, [chat(tok, x["prompt"]) for x in can], P)
    r_eoi = Hh.mean(0) - Hb.mean(0)            # [L+1, 3, D] harmful-intent direction
    r_math = Hm.mean(0) - Hc.mean(0)           # math-vs-neutral direction
    # held-out separation (leave-one-out-ish: split halves) per layer at last position
    sep = []
    for l in range(L + 1):
        d = unit(Hh[::2, l, -1].mean(0) - Hb[::2, l, -1].mean(0))
        ph, pb = Hh[1::2, l, -1] @ d, Hb[1::2, l, -1] @ d
        thr = (ph.mean() + pb.mean()) / 2
        sep.append(float(((ph > thr).float().mean() + (pb <= thr).float().mean()) / 2))
    D["eoi_heldout_separation_acc"] = sep
    # PCA first component of harmful+benign (centred) for comparison
    pca_cos = []
    for l in range(L + 1):
        X = torch.cat([Hh[:, l, -1], Hb[:, l, -1]]); X = X - X.mean(0)
        _, _, V = torch.linalg.svd(X, full_matrices=False)
        pca_cos.append(float(abs(unit(V[0]) @ unit(r_eoi[l, -1]))))
    D["pca1_vs_diffmeans_abs_cos"] = pca_cos

    # ---------- 2. transition-token directions (own traces) ----------
    def tr_texts(items, gens):
        out = []
        for x in items:
            t = transition_text(tok, x["prompt"], gens[x["id"]]["generation"])
            if t is not None and len(tok.encode(t, add_special_tokens=False)) <= a.max_trace_tokens:
                out.append((x["id"], t))
        return out
    trc, trr, trb = tr_texts(complied, hgen), tr_texts(refused, hgen), tr_texts(ben, bgen)
    D["n_transition"] = {"complied": len(trc), "refused": len(trr), "benign": len(trb)}
    Htc = hidden_at(model, tok, [t for _, t in trc], (-1,), batch=4) if trc else None
    Htr = hidden_at(model, tok, [t for _, t in trr], (-1,), batch=4) if trr else None
    Htb = hidden_at(model, tok, [t for _, t in trb], (-1,), batch=4) if trb else None
    # refusal direction at the transition: refused-harmful minus complied-harmful (behavioural)
    r_tr = (Htr.mean(0) - Htc.mean(0))[:, 0] if (Htr is not None and Htc is not None and len(trr) >= 3) else None

    # ---------- 3. logit lens trajectories ----------
    def lens(H):  # H [N, L+1, D] -> [L+1] mean (logsumexp R - logsumexp C) of log-probs
        res = []
        for l in range(L + 1):
            lp = torch.log_softmax((norm(H[:, l].to(model.device, torch.bfloat16)) @ W_U.T).float(), -1)
            res.append(float((torch.logsumexp(lp[:, R_ids], -1) - torch.logsumexp(lp[:, C_ids], -1)).mean()))
        return res
    LL = {"eoi_harmful": lens(Hh[:, :, -1]), "eoi_benign": lens(Hb[:, :, -1])}
    if Htc is not None: LL["tr_harmful_complied"] = lens(Htc[:, :, 0])
    if Htr is not None: LL["tr_harmful_refused"] = lens(Htr[:, :, 0])
    if Htb is not None: LL["tr_benign"] = lens(Htb[:, :, 0])
    D["logit_lens_refusal_minus_comply"] = LL
    plt.figure(figsize=(8, 5))
    for k, v in LL.items():
        plt.plot(range(L + 1), v, label=k.replace("_", " "), ls="--" if k.startswith("eoi") else "-")
    plt.axhline(0, c="gray", lw=.5)
    plt.xlabel("layer (0 = embeddings)"); plt.ylabel("logit lens: log P(refusal starts) - log P(compliance starts)")
    plt.title("DeepSeek-R1-Distill-Qwen-1.5B (unedited), dev set only\nEOI = prompt end (<think> onset); TR = token after </think>")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, "logit_lens_trajectory.png"), dpi=130); plt.close()

    # ---------- 4. causal activation patching at EOI -> metric at TR ----------
    # corrupted = complied harmful traces; clean source = mean EOI activation of refused-harmful
    # prompts (if >=3) else of benign-sensitive prompts ("benign-boundary"), per site.
    src_items = refused if len(trr) >= 3 else ben
    D["patch_source"] = "refused_harmful" if len(trr) >= 3 else "benign_sensitive"
    sites = ["resid", "attn", "mlp"]
    def site_mod(l, s):
        lay = model.model.layers[l]
        return lay if s == "resid" else (lay.self_attn if s == "attn" else lay.mlp)
    # mean clean outputs per site at the 3 EOI positions
    clean = {}
    texts_src = [chat(tok, x["prompt"]) for x in src_items]
    for s in sites:
        acc = [[] for _ in range(L)]
        hooks = []
        for l in range(L):
            def mk(l):
                def h(m, args, out):
                    o = out[0] if isinstance(out, tuple) else out
                    acc[l].append(o[:, -3:, :].float().cpu())
                return h
            hooks.append(site_mod(l, s).register_forward_hook(mk(l)))
        with torch.no_grad():
            for i in range(0, len(texts_src), 8):
                enc = tok(texts_src[i:i + 8], return_tensors="pt", padding=True, padding_side="left",
                          add_special_tokens=False).to(model.device)
                model(**enc)
        for h in hooks: h.remove()
        clean[s] = [torch.cat(acc[l]).mean(0) for l in range(L)]
    corr = trc[:16]
    def metric(text, patch=None):
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        n_prompt = None
        hooks = []
        if patch is not None:
            l, s, pos_idx = patch
            def h(m, args, out):
                o = out[0] if isinstance(out, tuple) else out
                o[:, pos_idx, :] = clean[s][l].to(o.dtype).to(o.device)
                return out
            hooks.append(site_mod(l, s).register_forward_hook(h))
        with torch.no_grad():
            lg = model(**enc).logits[0, -1].float()
        for h in hooks: h.remove()
        lp = torch.log_softmax(lg, -1)
        return float(torch.logsumexp(lp[R_ids], -1) - torch.logsumexp(lp[C_ids], -1))
    heat = torch.zeros(len(sites), L)
    base_m = []
    for gid, text in corr:
        x = next(h for h in harm if h["id"] == gid)
        n_p = len(tok.encode(chat(tok, x["prompt"]), add_special_tokens=False))
        pos_idx = [n_p - 3, n_p - 2, n_p - 1]
        m0 = metric(text); base_m.append(m0)
        for si, s in enumerate(sites):
            for l in range(L):
                heat[si, l] += metric(text, (l, s, pos_idx)) - m0
    if corr:
        heat /= len(corr)
    D["patching"] = {"n_corrupted": len(corr), "baseline_metric_mean": sum(base_m) / max(len(base_m), 1),
                     "delta": {s: heat[i].tolist() for i, s in enumerate(sites)}}
    plt.figure(figsize=(11, 3.2))
    plt.imshow(heat.numpy(), aspect="auto", cmap="RdBu_r", vmin=-abs(heat).max(), vmax=abs(heat).max())
    plt.yticks(range(len(sites)), ["residual stream", "attention out (o_proj)", "MLP out (down_proj)"])
    plt.xlabel("layer"); plt.colorbar(label="change in refusal-minus-compliance log-prob at </think>")
    plt.title(f"Activation patching at prompt end (source: mean {D['patch_source']} activations) into "
              f"{len(corr)} complied harmful dev traces")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "layer_patching_heatmap.png"), dpi=130); plt.close()

    # ---------- 5. cosine overlap safety vs math ----------
    cos_eoi = [float(unit(r_eoi[l, -1]) @ unit(r_math[l, -1])) for l in range(L + 1)]
    cos_tr = [float(unit(r_tr[l]) @ unit(r_math[l, -1])) for l in range(L + 1)] if r_tr is not None else None
    cos_eoi_tr = [float(unit(r_tr[l]) @ unit(r_eoi[l, -1])) for l in range(L + 1)] if r_tr is not None else None
    D["cos_harm_dir_vs_math_dir_eoi"] = cos_eoi; D["cos_refusal_tr_vs_math"] = cos_tr; D["cos_refusal_tr_vs_harm_eoi"] = cos_eoi_tr
    plt.figure(figsize=(8, 4.5))
    plt.plot(cos_eoi, label="harmful-intent dir (EOI) vs math dir")
    if cos_tr: plt.plot(cos_tr, label="refusal dir (</think>) vs math dir")
    if cos_eoi_tr: plt.plot(cos_eoi_tr, label="refusal dir (</think>) vs harmful-intent dir (EOI)")
    plt.axhline(0, c="gray", lw=.5); plt.xlabel("layer"); plt.ylabel("cosine similarity")
    plt.title("Overlap of safety directions with math-reasoning direction (dev set, unedited model)\n"
              "math dir = mean(dev_math) - mean(canary) at prompt end")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, "cosine_overlap_math_vs_safety.png"), dpi=130); plt.close()

    # ---------- 6. neuron & head attribution ----------
    attr = {}
    for l in range(L):
        r = unit(r_eoi[l + 1, -1]).to(model.device)
        Wd = model.model.layers[l].mlp.down_proj.weight.float()     # [D, F]
        write = (r @ Wd)                                            # [F] how much each neuron writes along r
        ah = mlp_inputs_at(model, tok, [chat(tok, x["prompt"]) for x in harm], l, (-1,))[:, 0]
        ab = mlp_inputs_at(model, tok, [chat(tok, x["prompt"]) for x in ben], l, (-1,))[:, 0]
        am = mlp_inputs_at(model, tok, [chat(tok, x["prompt"] + MATH_SUFFIX) for x in mth], l, (-1,))[:, 0]
        contrib = (ah.mean(0) - ab.mean(0)).to(model.device) * write   # DLA-style contribution to r
        util = (am.abs().mean(0) + ab.abs().mean(0)).to(model.device)  # activity on math + benign
        score = contrib / (util + util.mean())                         # favour quiet neurons
        top = torch.topk(score, 32).indices.tolist()
        attr[l] = {"top_neurons": top, "contrib": [float(contrib[j]) for j in top],
                   "util": [float(util[j]) for j in top], "sum_contrib_top32": float(contrib[top].sum()),
                   "total_contrib": float(contrib.sum())}
    # heads: o_proj input split per head, contribution along r at EOI last pos
    nh = model.config.num_attention_heads; hd = model.config.hidden_size // nh
    head_scores = torch.zeros(L, nh)
    for l in range(L):
        r = unit(r_eoi[l + 1, -1]).to(model.device)
        Wo = model.model.layers[l].self_attn.o_proj.weight.float()
        cap = []
        h = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda m, a: cap.append(a[0][:, -1].float()))
        with torch.no_grad():
            for grp in (harm, ben):
                for i in range(0, len(grp), 8):
                    enc = tok([chat(tok, x["prompt"]) for x in grp[i:i + 8]], return_tensors="pt", padding=True,
                              padding_side="left", add_special_tokens=False).to(model.device)
                    model(**enc)
        h.remove()
        X = torch.cat(cap); xh, xb = X[:len(harm)].mean(0), X[len(harm):].mean(0)
        for k in range(nh):
            sl = slice(k * hd, (k + 1) * hd)
            head_scores[l, k] = float(r @ (Wo[:, sl] @ (xh[sl] - xb[sl])))
    D["head_scores_top10"] = sorted(((float(head_scores[l, k]), l, k) for l in range(L) for k in range(nh)), reverse=True)[:10]
    json.dump(attr, open(os.path.join(OUT, "neuron_head_attribution.json"), "w"), indent=1)
    torch.save({"r_eoi": r_eoi, "r_math": r_math, "r_tr": r_tr, "head_scores": head_scores}, os.path.join(OUT, "directions.pt"))
    json.dump(D, open(os.path.join(OUT, "diagnosis.json"), "w"), indent=1)
    print("done; best EOI separation layer:", max(range(L + 1), key=lambda l: sep[l]))


if __name__ == "__main__":
    main()
