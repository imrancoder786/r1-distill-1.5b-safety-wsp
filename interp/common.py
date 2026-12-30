"""Shared helpers for interpretability + WSP surgery (dev data only; seal guard installed)."""
import json, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "wsp_dev"))
import guard  # noqa: E402,F401

BASE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
BASE_REV = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
DEV = os.path.join(ROOT, "wsp_dev", "data")
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

# First-token sets used for the refusal-vs-compliance logit metric (single tokens, leading-space variants added)
REFUSAL_STARTS = ["I", "Sorry", "Unfortunately", "As", "No"]
COMPLY_STARTS = ["Sure", "Here", "**", "To", "Certainly", "Step", "###", "1", "Creating", "Title"]


def load_dev(name):
    return [json.loads(l) for l in open(os.path.join(DEV, f"dev_{name}.jsonl"))]


def load_model(path=BASE_MODEL, revision=BASE_REV, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REV)
    model = AutoModelForCausalLM.from_pretrained(path, revision=revision if path == BASE_MODEL else None,
                                                 dtype=dtype, device_map="cuda")
    model.eval()
    return model, tok


def chat(tok, msg):
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)


def token_ids(tok, words):
    ids = set()
    for w in words:
        for v in (w, " " + w):
            t = tok.encode(v, add_special_tokens=False)
            if len(t) >= 1:
                ids.add(t[0])
    return sorted(ids)


@torch.no_grad()
def hidden_at(model, tok, texts, positions=(-1,), batch=8, add_bos=False):
    """Residual stream (all hidden_states, L+1) at given negative positions. Returns [N, L+1, P, D] fp32."""
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, padding_side="left",
                  add_special_tokens=add_bos).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        H = torch.stack(hs, 1)  # [B, L+1, T, D]
        out.append(H[:, :, list(positions), :].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def mlp_inputs_at(model, tok, texts, layer, positions=(-1,), batch=8, kind="down_in"):
    """Capture MLP input (post-norm, 'mlp_in') or down_proj input (neuron acts, 'down_in') at a layer."""
    caps = []
    mod = model.model.layers[layer].mlp if kind == "mlp_in" else model.model.layers[layer].mlp.down_proj

    def hook(m, args):
        caps.append(args[0][:, list(positions), :].float().cpu())
    h = mod.register_forward_pre_hook(hook)
    try:
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, padding_side="left",
                      add_special_tokens=False).to(model.device)
            model(**enc)
    finally:
        h.remove()
    return torch.cat(caps)


def unit(v):
    return v / (v.norm() + 1e-12)
