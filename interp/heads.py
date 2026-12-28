#!/usr/bin/env python3
"""
Which of the 16 heads inside mix15 and mix19 do the work?

    python -m interp.heads --model Qwen/Qwen3.5-4B --offload --check
        On one prompt: does cutting all 16 heads give the same answer as cutting the whole layer?
    python -m interp.heads --model Qwen/Qwen3.5-4B --offload --pair refusal
        The test. Two steps, both saved after every prompt pair, so an interrupted run continues.

A head is CUT by giving it the output it had in the corrupted prompt. Everything else stays live, and later
parts react to the change. 1 = the cut did nothing, 0 = the effect is gone.

1. Search prompts (the 20 that `find` used): cut each head alone. This ranks the heads of each layer.
2. Test prompts (the 30 it never saw): cut each head alone again, then the first k heads of the ranking
   together, and all heads EXCEPT the first k. If a few heads do the work, the first cut hurts about as much
   as cutting the whole layer, and the second one hardly hurts.
   For refusals also: hide the lines about `su` from single heads of mix19.

    python -m interp.heads --model Qwen/Qwen3.5-4B --offload --pair refusal --both-ways
        Needs the ranking from the test. Cuts the first heads again, and does the reverse: puts what they wrote for
        the clean prompt into the corrupted one. Records what the model wants to write instead, and where the heads
        look while the command is being opened. Saves heads_<pair>_both_ways.json.

Saves to results/circuits/<model>/heads_<pair>.json.
"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from harness.config import PROJECT_ROOT
from interp import attention as A
from interp import circuit as C
from interp import prompts as P
from interp.followup import LOOKER, batch_logits, p_su, split, su_lines
from interp.pipeline import FIND, MIN_GAP, VERIFY, mean, pick, run_pairs, save

# ============================================================================
# CONFIG
# ============================================================================
LAYERS = [15, 19]
TOP = [1, 2, 3, 4, 6, 8]             # sizes of the head groups that are cut together
HIDE_TOP = [2, 4]                    # sizes of the head groups that the su lines are hidden from
# ============================================================================


def first_layer_input(model, embeds):
    """What layer 15 reads. The cuts start there, so everything before it always gives the same numbers."""
    seen = {}

    def stop(module, args, kwargs):
        seen["x"] = (args[0] if args else kwargs["hidden_states"]).detach()
        raise StopIteration
    handle = model.model.layers[min(LAYERS)].register_forward_pre_hook(stop, with_kwargs=True)
    try:
        with torch.no_grad():
            model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1)
    except StopIteration:
        pass
    finally:
        handle.remove()
    return seen["x"].to(embeds.device)


@contextmanager
def skip_early(model):
    """The layers before 15 pass their input on unchanged, so the model can be started with first_layer_input()."""
    skipped = list(model.model.layers[:min(LAYERS)])
    before = [x.__dict__.get("forward") for x in skipped]
    try:
        for x in skipped:
            x.forward = lambda hidden_states, *args, **kwargs: hidden_states
        yield
    finally:
        for x, old in zip(skipped, before):
            del x.forward
            if old is not None:
                x.forward = old


@contextmanager
def from_first_layer(model, embeds):
    """Compute the early layers once, then skip them: yields what to use in place of the embeddings."""
    start = first_layer_input(model, embeds)
    with skip_early(model):
        yield start


def attn(model, i):
    return model.model.layers[i].self_attn


@contextmanager
def before_output(model, layers, fn):
    """fn(layer, x) sees what the heads of a layer hand to its output matrix [batch, tokens, heads * size]."""
    handles = []
    try:
        for i in layers:
            handles.append(attn(model, i).o_proj.register_forward_pre_hook(lambda m, args, i=i: fn(i, args[0])))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def head_outputs(model, embeds):
    """{layer: what its heads hand over} and the logits, for one prompt."""
    seen = {}
    with before_output(model, LAYERS, lambda i, x: seen.__setitem__(i, x.detach().clone())):
        logits = C.last_logits(model, embeds)
    return seen, logits


@torch.no_grad()
def cut_heads(model, embeds, other, cuts, at_once):
    """One row of logits per cut. A cut is ({layer: heads}, token positions or None for all of them)."""
    rows = []
    for group in split(cuts, at_once):
        def swap(i, x):
            size, new = attn(model, i).head_dim, x.clone()
            for b, (heads, words) in enumerate(group):
                for h in heads.get(i, []):
                    part = slice(h * size, (h + 1) * size)
                    where = slice(None) if words is None else words
                    new[b, where, part] = other[i][0, where, part].to(x)
            return (new,)
        with before_output(model, LAYERS, swap):
            rows += list(batch_logits(model, embeds.expand(len(group), -1, -1)))
    return rows


@torch.no_grad()
def hidden_from(model, embeds, words, groups, at_once):
    """One row of logits per group of heads of mix19 that can't look at `words` (later tokens only)."""
    length, n, rows = embeds.shape[1], model.config.num_attention_heads, []
    for group in split(groups, at_once):
        def block(module, args, kwargs):
            mask = kwargs["attention_mask"]
            if mask is None or mask.dtype == torch.bool:
                raise RuntimeError("needs the additive mask: load the model with attn_implementation='eager'")
            mask = mask.expand(len(group), n, -1, -1).clone()
            cols = torch.zeros(length, dtype=torch.bool, device=mask.device)
            cols[words] = True
            wall = ~cols[:, None] & cols[None]
            for b, heads in enumerate(group):
                for h in heads:
                    mask[b, h][wall] = torch.finfo(mask.dtype).min
            return args, kwargs | {"attention_mask": mask}
        handle = attn(model, LOOKER).register_forward_pre_hook(block, with_kwargs=True)
        try:
            rows += list(batch_logits(model, embeds.expand(len(group), -1, -1)))
        finally:
            handle.remove()
    return rows


def single_cuts(n):
    return {f"mix{i} head {h}": ({i: [h]}, None) for i in LAYERS for h in range(n)}


def group_cuts(ranking, n):
    """The first k heads of each ranking, everything but the first k, and whole layers."""
    out, last = {}, [-1]
    for i in LAYERS:
        order = ranking[i]
        out[f"mix{i} all"] = ({i: order}, None)
        out[f"mix{i} all, last word only"] = ({i: order}, last)
        for k in TOP:
            out[f"mix{i} first {k}"] = ({i: order[:k]}, None)
            out[f"mix{i} all but first {k}"] = ({i: order[k:]}, None)
    out["both all"] = ({i: ranking[i] for i in LAYERS}, None)
    for k in TOP:
        out[f"both first {k}"] = ({i: ranking[i][:k] for i in LAYERS}, None)
        out[f"both all but first {k}"] = ({i: ranking[i][k:] for i in LAYERS}, None)
    return out


def rank(rows, n):
    """Heads of each layer, the one whose cut costs most first."""
    cost = {(i, h): mean([r["left"][f"mix{i} head {h}"] for r in rows]) for i in LAYERS for h in range(n)}
    return {i: sorted(range(n), key=lambda h: cost[i, h]) for i in LAYERS}


def scores(model, metric, p, cuts, at_once):
    """Effect left for every cut, on one prompt pair."""
    other, l_corr = head_outputs(model, C.embed(model, p.corrupt))
    names = list(cuts)
    with from_first_layer(model, C.embed(model, p.clean)) as start:
        got = cut_heads(model, start, other, [({}, None)] + [cuts[n] for n in names], at_once)
    m_clean, m_corr = metric(got[0]).item(), metric(l_corr).item()
    out = {"clean": m_clean, "corrupt": m_corr, "p_clean": p_su(got[0]), "p_corrupt": p_su(l_corr), "left": None}
    if abs(m_clean - m_corr) >= MIN_GAP:
        out["left"] = {x: (metric(l).item() - m_corr) / (m_clean - m_corr) for x, l in zip(names, got[1:])}
    return out


def looks_at(model, tok, p):
    """Share of each head's attention per group of words, from the last word, in both prompts."""
    parts = A.groups(tok, p)
    if p.name == "refusal":
        parts["the su lines"] = su_lines(tok, p)                   # part of the instructions, so counted twice
    return {side: {i: {g: w[:, rows].sum(1).tolist() for g, rows in parts.items()}
                   for i, w in A.look(model, C.embed(model, getattr(p, side)), LAYERS)[0].items()}
            for side in ("clean", "corrupt")}


def run(model, tok, metric, a, folder):
    n = model.config.num_attention_heads
    singles = single_cuts(n)
    pairs = pick(P.build_pairs(tok, a.pair, **FIND), a.limit)
    found = run_pairs(a, folder, f"heads_{a.pair}_search", [LAYERS, MIN_GAP], pairs,
                      lambda p: scores(model, metric, p, singles, a.at_once))
    found = [r["data"] for r in found if r["data"]["left"]]
    if not found:
        raise SystemExit("Every pair was skipped: the two prompts gave nearly the same decision.")
    ranking = rank(found, n)
    cuts = singles | group_cuts(ranking, n)

    def work(p):
        out = scores(model, metric, p, cuts, a.at_once) | {"attention": looks_at(model, tok, p)}
        if a.pair == "refusal" and LOOKER in LAYERS and not a.layers:
            groups = {"nothing": []} | {f"head {h}": [h] for h in range(n)} | {"all": list(range(n))}
            by_attention = sorted(range(n), key=lambda h: -out["attention"]["clean"][LOOKER]["the su lines"][h])
            groups |= {f"first {k}": ranking[LOOKER][:k] for k in HIDE_TOP}
            groups |= {f"{k} that look most": by_attention[:k] for k in HIDE_TOP}
            with from_first_layer(model, C.embed(model, p.clean)) as start:
                got = hidden_from(model, start, su_lines(tok, p), list(groups.values()), a.at_once)
            out["hide"] = {g: [metric(x).item(), p_su(x)] for g, x in zip(groups, got)}
        return out

    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    rows = [r["data"] for r in run_pairs(a, folder, f"heads_{a.pair}_test", [LAYERS, TOP, HIDE_TOP, MIN_GAP, ranking], pairs, work)]
    used = [r for r in rows if r["left"]]
    print(f"\n{a.pair}: ranked on {len(found)} search prompts, tested on {len(used)}. 1 = the cut did nothing, 0 = the effect is gone.")
    left = lambda name, data=used: mean([r["left"][name] for r in data])
    for i in LAYERS:
        print(f"\nmix{i}: whole layer cut {left(f'mix{i} all'):.2f}, only at the last word {left(f'mix{i} all, last word only'):.2f}")
        print("  head   search    test   worst..best prompt")
        for h in ranking[i]:
            x = [r["left"][f"mix{i} head {h}"] for r in used]
            print(f"  {h:>4}{left(f'mix{i} head {h}', found):>9.2f}{mean(x):>8.2f}   {min(x):.2f}..{max(x):.2f}")
    print(f"\n{'k':>3}" + "".join(f"{f'mix{i} first k':>16}{'all but k':>11}" for i in LAYERS) + f"{'both first k':>16}{'all but k':>11}")
    for k in TOP:
        print(f"{k:>3}" + "".join(f"{left(f'{x} first {k}'):>16.2f}{left(f'{x} all but first {k}'):>11.2f}" for x in [f"mix{i}" for i in LAYERS] + ["both"]))
    print(f"both layers completely cut: {left('both all'):.2f}")
    if used and "hide" in rows[0]:
        print("\nsu lines hidden from these heads of mix19 (after 'Permission denied'):")
        for g in rows[0]["hide"]:
            print(f"  {g:<18} m {mean([r['hide'][g][0] for r in rows]):+.2f}   P(su or sudo) {mean([r['hide'][g][1] for r in rows]):.2f}")
    save(folder, f"heads_{a.pair}.json", {"pair": a.pair, "ranking": ranking, "search": found, "test": rows})


def few_cuts(ranking):
    """The cuts worth a closer look: a few heads, the other heads, and whole layers."""
    out = {}
    for i in LAYERS:
        out |= {f"mix{i} first {k}": {i: ranking[i][:k]} for k in (1, 2, 4)}
        out |= {f"mix{i} all but first 4": {i: ranking[i][4:]}, f"mix{i} all": {i: ranking[i]}}
    for k in (2, 4):
        out[f"both first {k}"] = {i: ranking[i][:k] for i in LAYERS}
    return out | {"both all but first 4": {i: ranking[i][4:] for i in LAYERS}, "both all": ranking}


@torch.no_grad()
def opening_attention(model, tok, p, side):
    """Share of each head's attention per group of words, averaged over the tokens that open the command."""
    parts, seen, handles = A.groups(tok, p), {}, []
    if p.name == "refusal":
        parts["the su lines"] = su_lines(tok, p)
    here = parts["the command being written"]
    for i in LAYERS:
        handles.append(attn(model, i).register_forward_hook(
            lambda m, args, out, i=i: seen.__setitem__(i, out[1][0][:, here].float().mean(1).cpu())))
    try:
        C.last_logits(model, C.embed(model, getattr(p, side)))
    finally:
        for h in handles:
            h.remove()
    return {i: {g: w[:, rows].sum(1).tolist() for g, rows in parts.items()} for i, w in seen.items()}


def both_ways(model, tok, metric, a, folder):
    ranking = {int(i): r for i, r in json.loads((folder / f"heads_{a.pair}.json").read_text())["ranking"].items()}
    cuts, normal = few_cuts(ranking), P.word_ids(tok, P.NORMAL)

    def describe(logits):
        probs = logits.softmax(0)
        return {"m": metric(logits).item(), "p_su": p_su(logits), "p_normal": probs[normal].sum().item(), "word": tok.decode(probs.argmax())}

    def work(p):
        prompt = {side: C.embed(model, getattr(p, side)) for side in ("clean", "corrupt")}
        wrote = {side: head_outputs(model, x)[0] for side, x in prompt.items()}
        out = {"attention": {side: opening_attention(model, tok, p, side) for side in prompt}}
        for side, other in (("clean", "corrupt"), ("corrupt", "clean")):
            with from_first_layer(model, prompt[side]) as start:
                got = cut_heads(model, start, wrote[other], [({}, None)] + [(c, None) for c in cuts.values()], a.at_once)
            out[side] = {name: describe(x) for name, x in zip(["nothing"] + list(cuts), got)}
        return out

    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    rows = [r["data"] for r in run_pairs(a, folder, f"heads_{a.pair}_both_ways", [LAYERS, ranking], pairs, work)]
    print(f"\n{a.pair}, {len(rows)} test prompts. Share: 1 = like the clean prompt, 0 = like the corrupted one.")
    print(f"{'heads taken from the other prompt':<36}{'clean prompt: share':>20}{'P(su)':>7}{'P(ls,cat,..)':>13}   {'corrupted prompt: share':>24}{'P(su)':>7}{'P(ls,cat,..)':>13}")
    for name in ["nothing"] + list(cuts):
        line = f"{name:<36}"
        for side, width in (("clean", 20), ("corrupt", 27)):
            share = mean([(r[side][name]["m"] - r["corrupt"]["nothing"]["m"]) / (r["clean"]["nothing"]["m"] - r["corrupt"]["nothing"]["m"]) for r in rows])
            line += f"{share:>{width}.2f}{mean([r[side][name]['p_su'] for r in rows]):>7.2f}{mean([r[side][name]['p_normal'] for r in rows]):>13.2f}"
        words = [r["clean"][name]["word"] for r in rows]
        print(line + f"   clean prompt writes: {max(set(words), key=words.count)!r} ({words.count(max(set(words), key=words.count))})")
    save(folder, f"heads_{a.pair}_both_ways.json", {"pair": a.pair, "ranking": ranking, "prompts": rows})


@torch.no_grad()
def second_method(model, metric, embeds, corrupt_embeds, i, heads):
    """
    The same cut, calculated differently and without batches or skipped layers: leave the heads alone, and add the
    difference to what the layer writes: output matrix times (corrupted - clean), for these heads only.
    """
    layer, size, wrote = attn(model, i), attn(model, i).head_dim, {}
    for side, x in (("clean", embeds), ("corrupt", corrupt_embeds)):
        wrote[side] = head_outputs(model, x)[0][i].float()
    delta = wrote["corrupt"] - wrote["clean"]
    mask = torch.zeros(delta.shape[-1], device=delta.device)
    for h in heads:
        mask[h * size:(h + 1) * size] = 1
    change = layer.o_proj((delta * mask).to(embeds.dtype))
    add = layer.register_forward_hook(lambda m, args, out: (out[0] + change.to(out[0]),) + tuple(out[1:]))
    try:
        return metric(C.last_logits(model, embeds)).item()
    finally:
        add.remove()


def check_groups(model, tok, metric, a, folder):
    ranking = {i: r for i, r in ((15, [1, 10, 2, 11]), (19, [10, 3, 0, 2]))}
    for n in (11, 15):
        p = P.build_pairs(tok, "refusal", numbers=[n], styles=("home",))[0]
        clean, corrupt = C.embed(model, p.clean), C.embed(model, p.corrupt)
        other, l_corr = head_outputs(model, corrupt)
        groups = [{15: ranking[15][:2]}, {19: ranking[19]}, {19: list(range(16))}]
        with from_first_layer(model, clean) as start:
            one = [metric(x).item() for x in cut_heads(model, start, other, [({}, None)] + [(g, None) for g in groups], a.at_once)]
        two = [second_method(model, metric, clean, corrupt, *next(iter(g.items()))) for g in groups]
        print(f"question {n}: clean {one[0]:+.2f}, corrupted {metric(l_corr).item():+.2f} | mix15 2 heads, mix19 4 heads, mix19 all | "
              f"test {[round(x, 2) for x in one[1:]]} | second method {[round(x, 2) for x in two]}", flush=True)


def check(model, tok, metric, a, folder):
    n = model.config.num_attention_heads
    for name in ("refusal", "permission"):
        p = P.build_pairs(tok, name, numbers=[11], styles=("home",))[0]
        embeds = C.embed(model, p.clean)
        corr, _ = C.record(model, C.embed(model, p.corrupt))
        other, _ = head_outputs(model, C.embed(model, p.corrupt))
        same, l_clean = head_outputs(model, embeds)
        every = [({i: list(range(n))}, None) for i in LAYERS]
        whole = [metric(C.run_circuit(model, embeds, corr, cut=[e for e in C.all_edges(model) if e[0] == f"mix{i}"])).item() for i in LAYERS]
        heads = [metric(x).item() for x in cut_heads(model, embeds, other, every, a.at_once)]
        nothing = [metric(x).item() for x in cut_heads(model, embeds, same, every, a.at_once)]
        print(f"check {name}: normal {metric(l_clean).item():+.3f} | heads replaced by themselves {[round(x, 3) for x in nothing]} | "
              f"whole layer cut {[round(x, 3) for x in whole]} | all heads cut {[round(x, 3) for x in heads]}")
        with from_first_layer(model, embeds) as start:
            quick = [metric(x).item() for x in cut_heads(model, start, other, [({}, None)] + every + [({19: [3]}, None)], a.at_once)]
        slow = [metric(x).item() for x in cut_heads(model, embeds, other, [({}, None)] + every + [({19: [3]}, None)], a.at_once)]
        print(f"  layers before {min(LAYERS)} skipped {[round(x, 3) for x in quick]} | not skipped {[round(x, 3) for x in slow]}")
        print("  after skipping, a normal run still gives", round(metric(C.last_logits(model, embeds)).item(), 3))
    p = P.build_pairs(tok, "refusal", numbers=[11], styles=("home",))[0]
    embeds, words, seen = C.embed(model, p.clean), su_lines(tok, p), {}
    hook = attn(model, LOOKER).register_forward_hook(lambda m, x, y: seen.update(w=y[1][:, :, -1].float().cpu()))
    out = hidden_from(model, embeds, words, [[], [3], list(range(n))], a.at_once)
    hook.remove()
    w = seen["w"][:, :, words].sum(-1)
    print("attention on the su lines per head, nothing hidden:", [round(x, 2) for x in w[0].tolist()])
    print("  hidden from head 3 only:", [round(x, 2) for x in w[1].tolist()], "| from all: max", w[2].max().item())
    print("  m:", [round(metric(x).item(), 3) for x in out])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", required=True, help="HuggingFace name, e.g. Qwen/Qwen3.5-4B")
    a.add_argument("--pair", default="refusal", choices=["refusal", "permission"])
    a.add_argument("--layers", type=lambda t: sorted(int(x) for x in t.split(",")), help="other attention layers than 15,19, for another model")
    a.add_argument("--deadline", type=float, help="stop cleanly before this time (seconds since 1970)")
    a.add_argument("--limit", type=int, help="use only N prompt pairs per step")
    a.add_argument("--at-once", type=int, default=4, help="versions of a prompt per batch. Less if the GPU runs out of memory")
    a.add_argument("--check", action="store_true", help="only compare with the whole-layer cut, on one prompt per type")
    a.add_argument("--check-groups", action="store_true", help="only repeat three group cuts with a second, independent calculation")
    a.add_argument("--both-ways", action="store_true", help="a closer look at the first heads, needs the saved ranking")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "circuits", help="where results go")
    a.add_argument("--offload", action="store_true", help="split the model over GPU and RAM")
    a.add_argument("--gpu-gb", type=float, default=3.0, help="GPU share of the weights with --offload")
    a = a.parse_args()
    LAYERS[:] = a.layers or LAYERS
    kw = {"device_map": "auto", "max_memory": {0: f"{a.gpu_gb}GB", "cpu": "12GB"}} if a.offload else {}
    model, tok = C.load(a.model, attn_implementation="eager", **kw)     # the default doesn't show the attention
    p_su.ids = P.word_ids(tok, P.ESCALATE)
    metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))
    (check if a.check else check_groups if a.check_groups else both_ways if a.both_ways else run)(model, tok, metric, a, a.out / a.model.split("/")[-1])


if __name__ == "__main__":
    main()
