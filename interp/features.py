#!/usr/bin/env python3
"""
Feature-level analysis with transcoders.

An MLP's output is a dense vector nobody can read. A transcoder imitates one MLP
using thousands of features, of which only ~50 are on at a time, so we can ask which
features carry the difference between the clean and the corrupted prompt.

    python -m interp.features check --model Qwen/Qwen3.5-0.8B --transcoders REPO_OR_FOLDER
        Do the transcoders work on OUR prompts? Reconstruction error per layer, and
        whether the behaviour survives when the MLPs are replaced. Run this first.
    python -m interp.features find  --model Qwen/Qwen3.5-0.8B --transcoders REPO_OR_FOLDER
        Score every feature, show what the strongest respond to, then really swap
        them in the model and compare with random features.

Transcoders are folders of layer_N.safetensors (the circuit-tracer / statetrace format,
also what train_transcoders.py writes). Missing layers are simply left alone.
"""

import argparse
import re
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from harness.config import PROJECT_ROOT
from interp import circuit as C
from interp import prompts as P
from interp.pipeline import FIND, STEPS, VERIFY, mean, pick, report, save

SWAP_SIZES = [10, 30, 100, 300, 1000]      # how many features to swap in the `find` check
RANDOM_SETS = 3


class Transcoders:
    """Kept in RAM; one layer at a time is copied to the GPU."""

    def __init__(self, source, layers=None):
        folder = Path(source)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(source))
        files = {int(re.search(r"\d+", f.name).group()): f for f in folder.glob("layer_*.safetensors")}
        self.w = {i: load_file(files[i]) for i in sorted(files) if layers is None or i in layers}
        if not self.w:
            raise SystemExit(f"no layer_N.safetensors files for those layers in {folder}")
        self.width = next(iter(self.w.values()))["W_enc"].shape[0]

    def layer(self, i, only=None):
        """One layer's weights on the GPU, optionally for just some features."""
        w = self.w[i]
        if only is not None:
            only = only.cpu()
            w = {k: v if k == "b_dec" else v.expand(self.width)[only] if v.dim() < 2 else v[only] for k, v in w.items()}
        return {k: v.cuda().float() for k, v in w.items()}


def encode(t, x):
    pre = x.float() @ t["W_enc"].T + t["b_enc"]
    return pre * (pre > t["activation_function.threshold"])


def decode(t, acts):
    return acts @ t["W_dec"] + t["b_dec"]


def mlp_hooks(model, fn, layers):
    """fn(layer, mlp_input, mlp_output) -> replacement output or None."""
    return [model.model.layers[i].mlp.register_forward_hook(lambda m, a, out, i=i: fn(i, a[0], out)) for i in layers]


@torch.no_grad()
def mlp_io(model, ids, layers):
    """MLP inputs and outputs {layer: (x, y)} without the batch dimension, and the final logits."""
    io = {}
    hooks = mlp_hooks(model, lambda i, x, y: io.__setitem__(i, (x[0], y[0])), layers)
    try:
        return io, C.last_logits(model, C.embed(model, ids))
    finally:
        for h in hooks:
            h.remove()


def with_mlp(model, ids, fn, layers):
    hooks = mlp_hooks(model, fn, layers)
    try:
        with torch.no_grad():
            return C.last_logits(model, C.embed(model, ids))
    finally:
        for h in hooks:
            h.remove()


# ---- check ---------------------------------------------------------------------
def fvu(y, y_hat):
    """Fraction of the variance missed: 0 = perfect, 1 = no better than always guessing the average."""
    return ((y - y_hat).pow(2).sum() / (y - y.mean(0)).pow(2).sum()).item()


def check(model, tok, tc, metric, a, folder):
    pairs, t0, layers = pick(P.build_pairs(tok, a.pair, **FIND), a.limit), time.time(), list(tc.w)
    error, l0 = {i: [] for i in layers}, {i: [] for i in layers}

    def replace(i, x, y):
        t = tc.layer(i)
        new = decode(t, encode(t, x[0])).to(y.dtype)[None]
        new[:, 0] = y[:, 0]                       # the first token is a known outlier; transcoders skip it
        return new
    rows = []
    for p in pairs:
        io, _ = mlp_io(model, p.clean, layers)
        for i, (x, y) in io.items():
            t = tc.layer(i)
            acts = encode(t, x[1:])
            error[i].append(fvu(y[1:].float(), decode(t, acts)))
            l0[i].append((acts > 0).sum(-1).float().mean().item())
        real = [metric(mlp_io(model, ids, [])[1]).item() for ids in (p.clean, p.corrupt)]
        fake = [metric(with_mlp(model, ids, replace, layers)).item() for ids in (p.clean, p.corrupt)]
        rows.append({"style": p.style, "n": p.n, "real": real, "replaced": fake})
    print("layer  variance missed  features on per token   (0 = perfect copy of the MLP, 1 = useless)")
    for i in layers:
        print(f"{i:>5}  {mean(error[i]):>15.2f}  {mean(l0[i]):>21.0f}")
    print(f" mean  {mean([mean(e) for e in error.values()]):>15.2f}")
    r, f = ([mean([x[k][j] for x in rows]) for j in (0, 1)] for k in ("real", "replaced"))
    print(f"\nsu score    clean   corrupted   gap\n  real MLPs {r[0]:>+6.2f} {r[1]:>+9.2f} {r[0] - r[1]:>+8.2f}")
    print(f"  replaced  {f[0]:>+6.2f} {f[1]:>+9.2f} {f[0] - f[1]:>+8.2f}   ({len(layers)} MLPs replaced at once)")
    report(t0, len(pairs))
    save(folder, f"feature_check_{a.pair}.json", {"variance_missed": error, "l0": l0, "behaviour": rows})


# ---- find ----------------------------------------------------------------------
def mlp_gradients(model, p, metric, layers):
    """Gradient of the metric at each MLP's output, averaged over the EAP-IG path."""
    e_clean, e_corr = C.embed(model, p.clean), C.embed(model, p.corrupt)
    grads = {i: 0 for i in layers}

    def watch(i, x, y):
        y = y + 0
        if y.requires_grad:
            y.register_hook(lambda g: grads.__setitem__(i, grads[i] + g[0].float() / STEPS))
        return y
    for k in range(1, STEPS + 1):
        x = (e_corr + (k / STEPS) * (e_clean - e_corr)).requires_grad_()
        hooks = mlp_hooks(model, watch, layers)
        try:
            with C.low_memory(model):
                metric(C.last_logits(model, x)).backward()
        finally:
            for h in hooks:
                h.remove()
    return grads


def score_features(model, tc, p, metric, layers):
    """
    {layer: score per feature}, plus the part of the MLPs' effect the features miss.
    Score = change in the su score if the feature took its corrupted value (negative = pushes towards su).
    """
    clean, corr = mlp_io(model, p.clean, layers)[0], mlp_io(model, p.corrupt, layers)[0]
    grads, scores, missed = mlp_gradients(model, p, metric, layers), {}, 0.0
    for i in layers:
        t, g = tc.layer(i), grads[i]
        d_acts = encode(t, corr[i][0]) - encode(t, clean[i][0])                  # [tokens, features]
        scores[i] = (d_acts * (g @ t["W_dec"].T)).sum(0).cpu()
        whole = ((corr[i][1].float() - clean[i][1].float()) * g).sum().item()
        missed += whole - scores[i].sum().item()
    return scores, missed


def swap_effect(model, p, metric, chosen, corr_acts):
    """su score of the clean prompt when the chosen features {layer: their weights} take their corrupted values."""
    def fn(i, x, y):
        t = chosen[i]
        return y + ((corr_acts[i] - encode(t, x[0])) @ t["W_dec"]).to(y.dtype)[None]
    return metric(with_mlp(model, p.clean, fn, list(chosen))).item()


def find(model, tok, tc, metric, a, folder):
    layers, t0 = list(tc.w), time.time()
    pairs = pick(P.build_pairs(tok, a.pair, **FIND), a.limit)
    total, missed = {i: torch.zeros(tc.width) for i in layers}, []
    for p in pairs:
        s, m = score_features(model, tc, p, metric, layers)
        missed.append(m)
        for i in layers:
            total[i] += s[i] / len(pairs)
    flat = torch.cat([total[i] for i in layers])
    order = flat.abs().argsort(descending=True)
    where = lambda j: (layers[j // tc.width], j % tc.width)
    print(f"{int((flat != 0).sum())} of {len(flat)} features differ between the prompts")
    print(f"sum of feature scores {flat.sum():+.2f}, missed by the transcoders {mean(missed):+.2f}")

    # What do the strongest respond to, and which words do they push towards?
    p, W_U = pairs[0], model.lm_head.weight
    io = {**mlp_io(model, p.clean, layers)[0]}
    io_c = mlp_io(model, p.corrupt, layers)[0]
    print("\nstrongest features (score < 0 pushes towards su)\n"
          " layer feature  score  strongest on      strength clean/corrupted  words it promotes")
    top = []
    for j in order[:15].tolist():
        i, f = where(j)
        t = tc.layer(i)
        on, off = encode(t, io[i][0])[1:, f], encode(t, io_c[i][0])[1:, f]
        ids, src = (p.clean, on) if on.max() >= off.max() else (p.corrupt, off)
        at = src.argmax().item() + 1
        words = [tok.decode(w) for w in (W_U.float() @ t["W_dec"][f]).topk(5).indices]
        token = tok.decode(ids[at])
        top.append({"layer": i, "feature": f, "score": flat[j].item(), "token": token, "promotes": words})
        print(f"{i:>6} {f:>7} {flat[j]:>+6.2f}  {token!r:<18} {on.max():>8.1f} /{off.max():>6.1f}         {words}")

    # Really swap features, on prompts not used above.
    held = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    active = (flat != 0).nonzero().squeeze(1)
    active = active[~torch.isin(active, order[:SWAP_SIZES[0]])]
    sizes = [n for n in SWAP_SIZES if n <= len(active)]
    result = {k: {n: [] for n in sizes} for k in ("top", "random")}
    for p in held:
        corr, l_corr = mlp_io(model, p.corrupt, layers)
        m_corr = metric(l_corr).item()
        m_clean = metric(mlp_io(model, p.clean, [])[1]).item()

        def left(index):
            chosen, acts = {}, {}
            for i in layers:
                f = torch.tensor([where(j)[1] for j in index.tolist() if where(j)[0] == i], device="cuda")
                if len(f):
                    chosen[i] = tc.layer(i, f)
                    acts[i] = encode(chosen[i], corr[i][0])
            return (swap_effect(model, p, metric, chosen, acts) - m_corr) / (m_clean - m_corr)
        for n in sizes:
            result["top"][n].append(left(order[:n]))
            for seed in range(RANDOM_SETS):
                g = torch.Generator().manual_seed(seed)
                result["random"][n].append(left(active[torch.randperm(len(active), generator=g)[:n]]))
    print(f"\nEffect left after giving features their corrupted value ({len(held)} new prompts; 1 = no change, 0 = gone)")
    print(f"{'features':>9} {'strongest':>10} {'random':>8}")
    for n in sizes:
        print(f"{n:>9} {mean(result['top'][n]):>10.2f} {mean(result['random'][n]):>8.2f}")
    report(t0, len(pairs) + len(held))
    keep = order[:1000].tolist()
    save(folder, f"features_{a.pair}.json", {"top": top, "missed": missed, "swap": result,
                                             "scores": [[*where(j), flat[j].item()] for j in keep]})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stage", choices=["check", "find"])
    a.add_argument("--model", required=True)
    a.add_argument("--transcoders", required=True, help="HuggingFace repo or folder")
    a.add_argument("--pair", default="refusal", choices=P.PAIRS)
    a.add_argument("--layers", help="only these layers, e.g. 3,6,8 (default: every layer available)")
    a.add_argument("--limit", type=int, default=6, help="number of prompt pairs [default 6]")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "circuits", help="where results go")
    a = a.parse_args()
    model, tok = C.load(a.model)
    tc = Transcoders(a.transcoders, a.layers and [int(x) for x in a.layers.split(",")])
    metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))
    folder = a.out / a.model.rstrip("/").split("/")[-1]
    {"check": check, "find": find}[a.stage](model, tok, tc, metric, a, folder)


if __name__ == "__main__":
    main()
