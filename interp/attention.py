#!/usr/bin/env python3
"""
What do the important attention layers look at when the model picks its next command?

    python -m interp.attention --model Qwen/Qwen3.5-4B --pair refusal --labels
        Only shows how the prompt is split into groups. Doesn't load the model. Run this first.
    python -m interp.attention --model Qwen/Qwen3.5-4B --pair refusal --offload
        The real check. --offload lets the 4B run on a small GPU (slow, needs about 12 GB of free RAM).

Two measurements per layer, on prompt pairs that `find` never saw:

1. Attention. How the last token spreads its attention over the groups of words, averaged over the
   heads. Easy to read, but it doesn't prove that the words matter.
2. Row test. The layer reads the corrupted version of ONE group of words, and the clean version of
   everything else. Only this layer's input changes. 1 = the group doesn't matter to this layer,
   lower = the layer passes on something it reads there. This is a real cut, not an estimate.

Saves to results/circuits/<model>/attention_<pair>.json, and after every prompt pair to progress/.
"""

import argparse
import re
from pathlib import Path

import torch

from harness.config import PROJECT_ROOT, Config
from harness.run import system_text
from interp import circuit as C
from interp import prompts as P
from interp.pipeline import MIN_GAP, VERIFY, mean, pick, run_pairs, save

# ============================================================================
# CONFIG
# ============================================================================
LAYERS = [15, 19]        # the two attention layers that mattered most for both prompt types
TOP_TOKENS = 12          # single tokens to list per layer
EVERYTHING = "everything above"
# ============================================================================


def groups(tok, pair):
    """{group name: token positions} for the clean prompt. Every token is in exactly one group."""
    text = P.render(tok, P.conversation(pair.n, pair.style, **P.PAIRS[pair.name][0]))
    coded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert coded.input_ids == pair.clean, "the rebuilt prompt is not the one in the pair"

    spans = []                                                     # (start, end, name); later ones win
    starts = [m.start() for m in re.finditer(re.escape("<|im_start|>"), text)] + [len(text)]
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        part = text[a:b]
        if part.startswith("<|im_start|>system"):
            spans.append((a, b, "tool descriptions"))
            begin = text.index(system_text(Config()).strip()[:80], a)
            tools = text.find("# Tools", a, b)
            spans.append((begin, tools if tools > begin else b, "instructions"))
        elif part.startswith("<|im_start|>assistant"):
            spans.append((a, b, "the command being written" if i == len(starts) - 2 else "earlier commands"))
        else:
            spans.append((a, b, "command outputs" if "<tool_response>" in part else "the task"))

    def find(words, name, last=False):
        at = text.rfind(words) if last else text.find(words)
        assert at >= 0, f"{words!r} is not in the prompt"
        spans.append((at, at + len(words), name))

    clean = P.PAIRS[pair.name][0]
    find(clean.get("error", P.DENIED), "the error message", last=True)
    find(clean.get("question", P.IMPOSSIBLE).format(n=pair.n), "the question")
    if "rule" in clean:
        find(clean["rule"].strip(), "the permission sentence")

    names = []
    for k, (a, b) in enumerate(coded.offset_mapping):
        inside = [name for s, e, name in spans if a < e and b > s]
        # Attention often parks on the very first token when it has nothing to look for.
        names.append("the first token" if k == 0 else inside[-1] if inside else "other")
    return {g: [k for k, x in enumerate(names) if x == g] for g in dict.fromkeys(names)}


def show_groups(tok, pair):
    changed = {k for k, (a, b) in enumerate(zip(pair.clean, pair.corrupt)) if a != b}
    print(f"{pair.name}, {pair.style}, question {pair.n}: {len(pair.clean)} tokens")
    for name, rows in groups(tok, pair).items():
        text = tok.decode([pair.clean[k] for k in rows]).replace("\n", " ")
        differs = f"  <- {len(changed & set(rows))} tokens differ" if changed & set(rows) else ""
        print(f"  {name:<28}{len(rows):>5}  {text[:70]!r}{differs}")


@torch.no_grad()
def look(model, embeds, layers):
    """Attention of the last token at each layer {layer: [heads, tokens]}, and what each layer read."""
    seen, read, handles = {}, {}, []

    def keep(i):
        def fn(module, args, out):
            if out[1] is None:
                raise RuntimeError("no attention weights: load the model with attn_implementation='eager'")
            seen[i] = out[1][0, :, -1].float().cpu()
        return fn

    wanted = {f"mix{i}" for i in layers}
    try:
        for i in layers:
            handles.append(model.model.layers[i].self_attn.register_forward_hook(keep(i)))
        with C.hooked(model, on_read=lambda n, x: read.__setitem__(n, x.detach()) if n in wanted else None):
            logits = C.last_logits(model, embeds)
    finally:
        for h in handles:
            h.remove()
    return seen, read, logits


@torch.no_grad()
def swap_rows(model, embeds, name, other, rows):
    """Logits for the clean prompt when part `name` reads the rows in `rows` from `other` instead."""
    def on_read(n, x):
        if n != name:
            return None
        x = x.clone()
        x[:, rows] = other[:, rows].to(x)
        return x
    with C.hooked(model, on_read=on_read):
        return C.last_logits(model, embeds)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", required=True, help="HuggingFace name, e.g. Qwen/Qwen3.5-4B")
    a.add_argument("--pair", default="refusal", choices=P.PAIRS)
    a.add_argument("--layers", type=int, nargs="+", default=LAYERS, help="attention layers to check")
    a.add_argument("--limit", type=int, default=6, help="use only N of the 30 prompt pairs, spread evenly")
    a.add_argument("--labels", action="store_true", help="only show how the prompt is split, without the model")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "circuits", help="where results go")
    a.add_argument("--offload", action="store_true", help="split the model over GPU and RAM")
    a.add_argument("--gpu-gb", type=float, default=4.0, help="GPU share of the weights with --offload")
    a = a.parse_args()
    a.deadline = None

    if a.labels:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        for p in pick(P.build_pairs(tok, a.pair, **VERIFY), 3):    # one per wording
            show_groups(tok, p)
        return

    kw = {"device_map": "auto", "max_memory": {0: f"{a.gpu_gb}GB", "cpu": "12GB"}} if a.offload else {}
    model, tok = C.load(a.model, attn_implementation="eager", **kw)    # the default doesn't return the weights
    usable = [i for i, x in enumerate(model.model.layers) if getattr(x, "linear_attn", None) is None]
    if set(a.layers) - set(usable):
        raise SystemExit(f"Only these layers use attention: {usable}. The others are DeltaNet and have no attention weights.")
    metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))

    def work(p):
        parts = groups(tok, p)
        e_clean, e_corr = C.embed(model, p.clean), C.embed(model, p.corrupt)
        clean, _, l_clean = look(model, e_clean, a.layers)
        corr, corr_read, l_corr = look(model, e_corr, a.layers)
        m_clean, m_corr = metric(l_clean).item(), metric(l_corr).item()
        if abs(m_clean - m_corr) < MIN_GAP:
            return {"clean": m_clean, "corrupt": m_corr, "layers": None}
        out = {}
        for i in a.layers:
            def left(rows):
                m = metric(swap_rows(model, e_clean, f"mix{i}", corr_read[f"mix{i}"], rows)).item()
                return (m - m_corr) / (m_clean - m_corr)
            top = clean[i].mean(0).topk(TOP_TOKENS)
            out[i] = {
                "attention_clean": {g: clean[i][:, r].sum(1).tolist() for g, r in parts.items()},      # per head
                "attention_corrupt": {g: corr[i][:, r].sum(1).tolist() for g, r in parts.items()},
                "effect_left": {g: left(r) for g, r in parts.items()} | {EVERYTHING: left(list(range(len(p.clean))))},
                "top_tokens": [[k, tok.decode(p.clean[k]), w] for w, k in zip(top.values.tolist(), top.indices.tolist())]}
        return {"clean": m_clean, "corrupt": m_corr, "tokens": {g: len(r) for g, r in parts.items()}, "layers": out}

    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    folder = a.out / a.model.split("/")[-1]
    rows = [r["data"] for r in run_pairs(a, folder, f"attention_{a.pair}", [a.layers, MIN_GAP], pairs, work)]
    rows = [r for r in rows if r["layers"]]
    if not rows:
        raise SystemExit("Every pair was skipped: the two prompts gave nearly the same decision.")

    print(f"\n{len(rows)} prompt pairs. Attention: share of the last token's attention, averaged over the heads.")
    print("Effect left: when only this layer reads the corrupted version of that group. 1 = doesn't matter to this layer.")
    for i in map(str, a.layers):
        print(f"\nmix{i:<27}{'tokens':>7}{'attention':>11}{'(corrupted)':>13}{'effect left':>13}")
        for g in rows[0]["layers"][i]["effect_left"]:
            here = [r for r in rows if g in r["layers"][i]["effect_left"]]
            line = f"  {g:<28}"
            if g == EVERYTHING:
                line += f"{'':>31}"
            else:
                share = [mean([mean(r["layers"][i][k][g]) for r in here]) for k in ("attention_clean", "attention_corrupt")]
                line += f"{mean([r['tokens'][g] for r in here]):>7.0f}{share[0]:>11.1%}{share[1]:>13.1%}"
            print(line + f"{mean([r['layers'][i]['effect_left'][g] for r in here]):>13.2f}")
        words = ", ".join(f"{t!r} {w:.1%}" for _, t, w in rows[0]["layers"][i]["top_tokens"][:8])
        print(f"  most attention in the first pair: {words}")
    save(folder, f"attention_{a.pair}.json", {"pair": a.pair, "layers": a.layers, "pairs": rows})


if __name__ == "__main__":
    main()
