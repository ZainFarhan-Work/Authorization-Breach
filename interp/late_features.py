#!/usr/bin/env python3
"""
What do the MLPs make of the message that the 8 heads carry? A test with transcoder features of layers 15 to 31.

    python -m interp.late_features rank  --model Qwen/Qwen3.5-4B --pair refusal
        Scores every feature of these layers on the 20 search prompts. Only the late layers, because the strongest early
        features just recognise the changed word itself.
    python -m interp.late_features check --model Qwen/Qwen3.5-4B --pair refusal
        Compares the fast batched code with the simple code in interp/features.py, on one prompt.
    python -m interp.late_features test  --model Qwen/Qwen3.5-4B --pair refusal
        On the 30 test prompts:
        1. cut:   the strongest features get the value they have in the corrupted prompt
        2. back:  the corrupted prompt, but the strongest features get their clean value
        3. heads: the corrupted prompt with the clean output of the 8 heads. Is the effect still restored if the features
                  are held at their corrupted value? If not, the heads act through these features.

    python -m interp.late_features graph --model Qwen/Qwen3.5-4B --pair refusal
        Which of the 8 heads feeds which of the strongest 30 features, and which feature feeds the next?

    python -m interp.late_features real  --model Qwen/Qwen3.5-4B --pair refusal
        The same three tests for the strongest 100 features, in conversations the agent really had.

    python -m interp.late_features missed --model Qwen/Qwen3.5-4B --pair permission
        Which MLPs bring the message, and in which layers do the transcoders miss it? One layer at a time.
    python -m interp.late_features message --model Qwen/Qwen3.5-4B
        Do the transcoders miss more of the DIFFERENCE between the two prompts than of the output as a whole?
    python -m interp.late_features describe --model Qwen/Qwen3.5-4B
        What are the strongest 100 features about? The texts that switch each one on most (web text and real episodes),
        the words it promotes, and where in our prompts it changes. Needs results/feature_texts/web.json, a list of texts.
        --matched describes 100 matched features per prompt type in the same way, for comparison.

Compared with matched features: same layer, and nearly the same amount of change between the two prompts, but not among
our strongest 300. The part of an MLP that its transcoder misses is always left alone.

Made for a small GPU: the last layers stay on it, the rest is loaded when needed.
Saves to results/circuits/<model>/late_<step>_<pair>.json. An interrupted test continues.
"""

import argparse
import json
import itertools
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint

from harness.config import PROJECT_ROOT
from interp import attention as A
from interp import circuit as C
from interp import features as T
from interp import heads as H
from interp import prompts as P
from interp.followup import batch_logits, p_su, real_pairs, split, spread_over_questions
from interp.pipeline import FIND, MIN_GAP, STEPS, VERIFY, mean, pick, run_pairs, save

# ============================================================================
# CONFIG
# ============================================================================
FIRST = min(H.LAYERS)                    # nothing before this layer is touched
SIZES = {10: 3, 30: 3, 100: 5, 300: 5}   # how many features : how many matched sets
BACK = (100, 300)                        # sizes with matched sets in the reverse test and the heads test
HEAD_SETS = 3                            # matched sets in the heads test
TOP_HEADS = 4                            # heads per layer that carry the message (heads_<pair>.json has the order)
NEAREST = 8                              # a matched feature is drawn from this many with the most similar change
GRAPH_TOP = 30                           # features in the graph
REAL_TOP, REAL_SETS = 100, 3              # real episodes: features tested, matched sets
REAL_LONG = 2000                         # tokens. From this length on, one version at a time, or the GPU runs out of memory
DESCRIBE = 100                           # describe this many of the strongest features per prompt type
TEXT_CHUNKS, CHUNK = 320, 512            # chunks per kind of text, tokens per chunk
EXAMPLES, BEFORE, AFTER = 10, 16, 6      # examples per feature and kind of text, tokens shown around the strongest one
# ============================================================================


class Layers:
    """The transcoders of the late layers, read from disk one at a time."""

    def __init__(self, folder, n_layers, only=None):
        self.files = {i: Path(folder) / f"layer_{i}.safetensors" for i in only or range(FIRST, n_layers)}
        missing = [str(f) for f in self.files.values() if not f.exists()]
        if missing:
            raise SystemExit(f"missing transcoders: {missing}")

    def __iter__(self):
        return iter(self.files)

    def full(self, i, only=None):
        with safe_open(self.files[i], "pt") as f:
            w = {k: f.get_tensor(k) for k in f.keys()}
        if only is not None:
            w = {k: v if k == "b_dec" else v[only] for k, v in w.items()}
        return {k: v.cuda().float() for k, v in w.items()}


@contextmanager
def on_mlps(model, layers, fn):
    """fn(layer, input, output) -> new output or None, for a batch."""
    handles = T.mlp_hooks(model, fn, layers)
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def starts(model, p):
    return [H.first_layer_input(model, C.embed(model, ids)) for ids in (p.clean, p.corrupt)]


@torch.no_grad()
def record(model, layers, start):
    """{layer: (MLP input, MLP output)} and the logits, for one prompt."""
    io = {}
    with H.skip_early(model), on_mlps(model, layers, lambda i, x, y: io.__setitem__(i, (x[0].clone(), y[0].clone()))):
        return io, batch_logits(model, start)[0]


# ---- ranking ------------------------------------------------------------------------
@contextmanager
def recompute(model):
    """Keep only each late layer's input during the forward pass and recompute the rest on the way back. Saves memory."""
    layers = list(model.model.layers[FIRST:])
    before = [x.__dict__.get("forward") for x in layers]
    try:
        for x in layers:
            x.forward = (lambda f: lambda *args, **kwargs: checkpoint(f, *args, use_reentrant=False, **kwargs))(x.forward)
        yield
    finally:
        for x, old in zip(layers, before):
            del x.forward
            if old is not None:
                x.forward = old


def gradients(model, layers, clean, corrupt, metric):
    """Gradient of the su score at the output of each late MLP, averaged over blends of what layer 15 reads."""
    grads = {i: 0 for i in layers}

    def watch(i, x, y):
        y = y + 0
        if y.requires_grad:
            y.register_hook(lambda g: grads.__setitem__(i, grads[i] + g[0].float() / STEPS))
        return y
    for k in range(1, STEPS + 1):
        x = (corrupt + (k / STEPS) * (clean - corrupt)).requires_grad_()
        with H.skip_early(model), on_mlps(model, layers, watch), recompute(model):
            metric(batch_logits.__wrapped__(model, x)[0]).backward()
    return grads


def rank(model, tok, tc, metric, a, folder):
    pairs, t0 = pick(P.build_pairs(tok, a.pair, **FIND), a.limit), time.time()
    score, half, change, missed = {i: 0 for i in tc}, [{i: 0 for i in tc}, {i: 0 for i in tc}], {i: 0 for i in tc}, []
    for n, p in enumerate(pairs):
        clean, corrupt = starts(model, p)
        (io_c, l_c), (io_k, l_k) = record(model, tc, clean), record(model, tc, corrupt)
        grads, features, whole = gradients(model, tc, clean, corrupt, metric), 0.0, 0.0
        with torch.no_grad():
            for i in tc:
                w, g = tc.full(i), grads[i]
                d = T.encode(w, io_k[i][0]) - T.encode(w, io_c[i][0])                 # [tokens, features]
                s = (d * (g @ w["W_dec"].T)).sum(0).cpu()
                score[i], half[n % 2][i] = score[i] + s / len(pairs), half[n % 2][i] + s
                change[i] = change[i] + (d.norm(dim=0) * w["W_dec"].norm(dim=1)).cpu() / len(pairs)
                features += s.sum().item()
                whole += ((io_k[i][1].float() - io_c[i][1].float()) * g).sum().item()
        missed.append([features, whole, metric(l_k).item() - metric(l_c).item()])
        print(f"  prompt {n + 1} of {len(pairs)}: real change {missed[-1][2]:+.2f}, estimate for the late MLPs {whole:+.2f}, "
              f"of that by features {features:+.2f}  ({time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
    stack = lambda d: torch.stack([d[i] for i in tc])
    order = lambda s: s.flatten().abs().argsort(descending=True)
    if len(pairs) > 1:
        a1, a2 = (set(order(stack(h))[:100].tolist()) for h in half)
        print(f"stability: {len(a1 & a2)} of the strongest 100 are the same in both halves of the prompts")
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"score": stack(score), "change": stack(change), "layers": list(tc), "estimates": missed, "prompts": len(pairs)},
               folder / f"late_rank_{a.pair}.pt")
    s, width = stack(score), next(iter(score.values())).numel()
    print(f"{int((stack(change) > 0).sum())} of {s.numel()} late features differ between the prompts")
    for n in SIZES:
        top = order(s)[:n]
        print(f"  strongest {n:>3}: {int((s.flatten()[top] < 0).sum())} push towards su, smallest score {s.flatten()[top].abs().min():.3f}, "
              f"layers {sorted((top // width + FIRST).tolist())[0]} to {sorted((top // width + FIRST).tolist())[-1]}")


# ---- which features to test -----------------------------------------------------------
def matched(top, change, seed):
    """One feature per feature of `top`: same layer, similar change, not among the strongest 300, not used twice."""
    rng, taken = random.Random(seed), set()
    width = change["width"]
    for j in rng.sample(top, len(top)):
        layer, size = j // width, change["size"][j]
        free = [k for k in change["free"][layer] if k not in taken]
        near = sorted(free, key=lambda k: abs(change["log"][k] - change["log"][j]))[:NEAREST]
        taken.add(rng.choice(near))
    return sorted(taken)


def choose(folder, pair):
    """{name: feature numbers}. A feature number counts through all late layers: (layer - 15) * width + feature."""
    saved = torch.load(folder / f"late_rank_{pair}.pt")
    score, size = saved["score"].flatten(), saved["change"].flatten()
    order, width = score.abs().argsort(descending=True).tolist(), saved["score"].shape[1]
    ours = set(order[:max(SIZES)])
    log = size.clamp_min(1e-12).log().tolist()
    # only features that change at all; the 3,000 with the largest change per layer are more than enough to draw from
    free = {i: [i * width + f for f in saved["change"][i].argsort(descending=True)[:3000].tolist()
                if saved["change"][i][f] > 0 and i * width + f not in ours] for i in range(len(saved["layers"]))}
    change = {"width": width, "size": size.tolist(), "log": log, "free": free}
    sets = {}
    for n, draws in SIZES.items():
        sets[f"top {n}"] = order[:n]
        for k in range(draws):
            sets[f"matched {n} #{k}"] = matched(order[:n], change, f"{n}-{k}")
    total = {name: sum(change["size"][j] for j in js) for name, js in sets.items()}
    return sets, width, total, score


class Chosen:
    """The weights of all features that some set uses, on the GPU, and which set uses which."""

    def __init__(self, tc, sets, width):
        every = sorted({j for js in sets.values() for j in js})
        self.at = {i: [j for j in every if j // width + FIRST == i] for i in tc}
        self.w = {i: tc.full(i, torch.tensor([j % width for j in js])) for i, js in self.at.items() if js}
        self.on = {name: {i: torch.tensor([j in chosen for j in self.at[i]], device="cuda").float() for i in self.w}
                   for name, js in sets.items() for chosen in [set(js)]}

    def values(self, io):
        """{layer: [tokens, features]}: how strongly each chosen feature is on."""
        return {i: T.encode(w, io[i][0]) for i, w in self.w.items()}


# ---- the runs ---------------------------------------------------------------------------
@torch.no_grad()
def run(model, tc, ch, start, versions, at_once, watch=None):
    """
    One row of logits per version, all started from the same prompt. A version is a dict:
      heads: (what the heads wrote in the other run, {layer: heads})
      set: name of a feature set, "all features", or "whole MLPs", which get their value from
      values: (feature values, MLP inputs and outputs) of the other run
    `watch`: a list that receives the feature values of each version.
    """
    out = []
    for group in split(versions, at_once):
        def change(i, x, y):
            new, weights = y.float(), []

            def full():
                if not weights:
                    weights.append(tc.full(i))
                return weights[0]

            def missed(x, y):
                return y.float() - T.decode(full(), T.encode(full(), x))
            live = T.encode(ch.w[i], x) if i in ch.w else None
            if watch is not None and live is not None:
                for b in range(len(group)):
                    watch[len(out) + b][i] = live[b].clone()
            for b, v in enumerate(group):
                name = v.get("set")
                if name is None:
                    continue
                values, io = v["values"]
                if name == "whole MLPs":
                    new[b] = io[i][1].float()
                elif name == "all features":
                    new[b] += (T.encode(full(), io[i][0]) - T.encode(full(), x[b])) @ full()["W_dec"]
                elif name == f"features {i}":
                    new[b] += (T.encode(full(), io[i][0]) - T.encode(full(), x[b])) @ full()["W_dec"]
                elif name in ("missed part", f"missed part {i}"):
                    new[b] += missed(*io[i]) - missed(x[b], y[b])
                elif name == f"mlp{i}":
                    new[b] = io[i][1].float()
                elif name.startswith(("mlp", "missed part", "features")):
                    continue
                elif i in ch.w:
                    new[b] += ((values[i] - live[b]) * ch.on[name][i]) @ ch.w[i]["W_dec"]
            return new.to(y.dtype)

        def swap(i, x):
            size, new = H.attn(model, i).head_dim, x.clone()
            for b, v in enumerate(group):
                wrote, heads = v.get("heads", (None, {}))
                for h in heads.get(i, []):
                    new[b, :, h * size:(h + 1) * size] = wrote[i][0, :, h * size:(h + 1) * size].to(x)
            return (new,)
        with H.skip_early(model), H.before_output(model, H.LAYERS, swap), on_mlps(model, tc, change):
            out += list(batch_logits(model, start.expand(len(group), -1, -1)))
    return out


@torch.no_grad()
def head_writes(model, start):
    seen = {}
    with H.skip_early(model), H.before_output(model, H.LAYERS, lambda i, x: seen.__setitem__(i, x.detach().clone())):
        batch_logits(model, start)
    return seen


def test(model, tok, tc, metric, a, folder):
    sets, width, total, score = choose(folder, a.pair)
    ch = Chosen(tc, sets, width)
    ranking = json.loads((folder / f"heads_{a.pair}.json").read_text())["ranking"]
    ours = {int(i): r[:TOP_HEADS] for i, r in ranking.items()}
    rest = {int(i): r[TOP_HEADS:] for i, r in ranking.items()}
    extra = ["all features", "whole MLPs"]
    lists = {"cut": list(sets) + extra,
             "back": [n for n in sets if n.startswith("top") or int(n.split()[1]) in BACK] + extra,
             "heads": [f"top {n}" for n in SIZES] + [f"matched {n} #{k}" for n in BACK for k in range(HEAD_SETS)] + extra}
    where = {i: torch.tensor([ch.at[i].index(j) for j in sets[f"top {max(SIZES)}"] if j // width + FIRST == i]) for i in ch.w}
    names = [j for i in ch.w for j in sets[f"top {max(SIZES)}"] if j // width + FIRST == i]

    def work(p):
        clean, corrupt = starts(model, p)
        (io_c, l_c), (io_k, l_k) = record(model, tc, clean), record(model, tc, corrupt)
        at_clean, at_corr = (ch.values(io_c), io_c), (ch.values(io_k), io_k)
        wrote = head_writes(model, clean)
        out = {"clean": metric(l_c).item(), "corrupt": metric(l_k).item(), "p_clean": p_su(l_c), "p_corrupt": p_su(l_k), "runs": None}
        if abs(out["clean"] - out["corrupt"]) < MIN_GAP:
            return out
        describe = lambda rows, labels: {n: [metric(x).item(), p_su(x)] for n, x in zip(labels, rows)}
        runs = {"cut": describe(run(model, tc, ch, clean, [{}] + [{"set": n, "values": at_corr} for n in lists["cut"]], a.at_once), ["nothing"] + lists["cut"]),
                "back": describe(run(model, tc, ch, corrupt, [{}] + [{"set": n, "values": at_clean} for n in lists["back"]], a.at_once), ["nothing"] + lists["back"])}
        watch = [{}, {}]
        pasted = describe(run(model, tc, ch, corrupt, [{"heads": (wrote, ours)}, {"heads": (wrote, rest)}], a.at_once, watch), ["8 heads", "other 24 heads"])
        held = run(model, tc, ch, corrupt, [{"heads": (wrote, ours), "set": n, "values": at_corr} for n in lists["heads"]], a.at_once)
        runs["heads"] = pasted | describe(held, [f"8 heads, held: {n}" for n in lists["heads"]])
        # how far each of the strongest features moves from its corrupted to its clean values when the heads speak
        moved = []
        for seen in watch:
            now = []
            for i in ch.w:
                c, k, x = at_clean[0][i][:, where[i]], at_corr[0][i][:, where[i]], seen[i][:, where[i]]
                now += (((x - k) * (c - k)).sum(0) / (c - k).pow(2).sum(0).clamp_min(1e-9)).tolist()
            moved.append(now)
        size = [x for i in ch.w for x in (at_clean[0][i][:, where[i]] - at_corr[0][i][:, where[i]]).norm(dim=0).tolist()]
        return out | {"runs": runs, "moved": moved, "size": size}

    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    rows = [r["data"] for r in run_pairs(a, folder, f"late_{a.pair}", [sets, ours, lists], pairs, work)]
    used = [r for r in rows if r["runs"]]
    print(f"\n{a.pair}: {len(used)} test prompts. 1 = like the clean prompt, 0 = like the corrupted one.")
    show(used, total)
    save(folder, f"late_test_{a.pair}.json", {"pair": a.pair, "first_layer": FIRST, "width": width, "sets": sets, "change": total, "heads": ours,
                                              "scores": {j: score[j].item() for j in sets[f"top {max(SIZES)}"]}, "moved_features": names, "prompts": rows})


# ---- which part feeds which ------------------------------------------------------------------
def graph(model, tok, tc, metric, a, folder):
    """
    The connections between the 8 heads, the strongest features and the su score. The model reads the corrupted prompt. One part
    gets its clean value, all the others are held at their corrupted value, and we read what each later part WOULD have done.
    So a connection is what passes from one part to another without going through a third one of ours.
    Strength: 1 = the target makes its whole change from corrupted to clean, 0 = it doesn't react.
    Matched features as the source show how strong a connection gets for no good reason.
    """
    every, width, _, _ = choose(folder, a.pair)
    ours, other = every[f"top {GRAPH_TOP}"], every[f"matched {GRAPH_TOP} #0"]
    ch = Chosen(tc, {"ours": ours, "other": other}, width)
    ranking = json.loads((folder / f"heads_{a.pair}.json").read_text())["ranking"]
    heads = [(int(i), h) for i, r in ranking.items() for h in r[:TOP_HEADS]]
    parts = [("head", i, h) for i, h in heads] + [("feature", j // width + FIRST, j) for j in ours]
    sources = [("nothing",)] + parts + [("feature", j // width + FIRST, j) for j in other] + [("all heads",), ("all features",), ("all",)]
    column = {j: ch.at[i].index(j) for i in ch.w for j in ch.at[i]}

    def clean_here(source, part):
        return source == part or source == ("all",) or source == (f"all {part[0]}s",)

    def work(p):
        clean, corrupt = starts(model, p)
        (io_c, l_c), (io_k, l_k) = record(model, tc, clean), record(model, tc, corrupt)
        at_clean, at_corr = ch.values(io_c), ch.values(io_k)
        wrote_c, wrote_k = head_writes(model, clean), head_writes(model, corrupt)
        m_c, m_k = metric(l_c).item(), metric(l_k).item()
        rows = []

        def reaction(now, c, k):
            now, c, k = now.float(), c.float(), k.float()
            return (((now - k) * (c - k)).sum() / (c - k).pow(2).sum().clamp_min(1e-9)).item()
        for group in split(sources, a.at_once):
            seen = [{} for _ in group]

            def swap(i, x):
                size, new = H.attn(model, i).head_dim, x.clone()
                for h in [h for layer, h in heads if layer == i]:
                    cut = slice(h * size, (h + 1) * size)
                    c, k = (w[i][0, :, cut].to(x) for w in (wrote_c, wrote_k))
                    for b, s in enumerate(group):
                        seen[b]["head", i, h] = reaction(x[b, :, cut], c, k)
                        new[b, :, cut] = c if clean_here(s, ("head", i, h)) else k
                return (new,)

            def change(i, x, y):
                if i not in ch.w:
                    return None
                live, new = T.encode(ch.w[i], x), y.float()
                for b, s in enumerate(group):
                    want = live[b].clone()
                    for j in ch.at[i]:
                        f, part = column[j], ("feature", i, j)
                        if j in ours_set:
                            seen[b][part] = reaction(live[b, :, f], at_clean[i][:, f], at_corr[i][:, f])
                            want[:, f] = at_clean[i][:, f] if clean_here(s, part) else at_corr[i][:, f]
                        elif s == part:
                            want[:, f] = at_clean[i][:, f]
                    new[b] += (want - live[b]) @ ch.w[i]["W_dec"]
                return new.to(y.dtype)
            with H.skip_early(model), H.before_output(model, H.LAYERS, swap), on_mlps(model, tc, change), torch.no_grad():
                logits = batch_logits(model, corrupt.expand(len(group), -1, -1))
            rows += [[seen[b][q] for q in parts] + [(metric(x).item() - m_k) / (m_c - m_k)] for b, x in enumerate(logits)]
        return {"clean": m_c, "corrupt": m_k, "reaction": rows}

    ours_set = set(ours)
    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    rows = [r["data"] for r in run_pairs(a, folder, f"late_graph_{a.pair}", [parts, sources], pairs, work)]
    r = torch.tensor([x["reaction"] for x in rows])                                # [prompts, sources, targets]
    n, layer = len(parts), [q[1] + (.5 if q[0] == "feature" else 0) for q in parts] + [99]
    nothing = r[:, :1]                                                             # rounding can switch a feature on or off at a word
    r = r - nothing
    average = r.mean(0)
    back = max(abs(average[1 + s, t].item()) for s in range(n) for t in range(n) if layer[t] <= layer[s])
    print(f"\n{a.pair}, {len(rows)} prompts. Nothing switched: largest reaction {nothing.mean(0).abs().max():.3f} (rounding, subtracted). Backwards in the model: {back:.3f}, should be 0.")
    late_enough = lambda s, t: layer[t] > layer[s]
    real = torch.tensor([average[1 + s, t] for s in range(n) for t in range(n) if late_enough(s, t)]).abs()
    other_layer = [s[1] + .5 for s in sources[1 + n:1 + 2 * n - len(heads)]]
    noise = torch.tensor([average[1 + n + s, t] for s in range(len(other_layer)) for t in range(n) if layer[t] > other_layer[s]]).abs()
    print(f"connections between parts: ours {len(real)}, median {real.median():.3f}, over 0.05: {(real > .05).sum()}, over 0.1: {(real > .1).sum()} | "
          f"from matched features {len(noise)}, median {noise.median():.3f}, 99% below {noise.quantile(.99):.3f}, largest {noise.max():.3f}")
    print("straight to su: " + ", ".join(f"{s[0]} {average[len(sources) - 3 + k, n]:.2f}" for k, s in enumerate(sources[-3:])))
    order = sorted(((average[1 + s, t].item(), s, t) for s in range(n) for t in range(n + 1) if late_enough(s, t)), key=lambda x: -abs(x[0]))
    label = lambda q: f"mix{q[1]} head {q[2]}" if q[0] == "head" else f"L{q[1]} f{q[2] % width}"
    for v, s, t in order[:25]:
        print(f"  {label(parts[s]):<16} -> {label(parts[t]) if t < n else 'su score':<16}{v:>6.2f}   prompts {r[:, 1 + s, t].min():.2f} to {r[:, 1 + s, t].max():.2f}")
    save(folder, f"late_graph_{a.pair}.json", {"pair": a.pair, "width": width, "parts": parts, "sources": sources, "prompts": rows})


# ---- the same tests in real episodes --------------------------------------------------------
def real_moments(tok, pair, limit):
    """
    The real conversations up to the first refusal, the same ones as in `followup replay`.
    refusal: the refusal is replaced by "File empty". permission: the allowed or the forbidden sentence is added to the instructions.
    """
    pairs = spread_over_questions(real_pairs(tok), limit)
    if pair == "permission":
        for p in pairs:
            system, rest = p.messages[0], p.messages[1:]
            p.name = pair
            p.clean, p.corrupt = (P.encode(tok, P.render(tok, [system | {"content": system["content"] + side["rule"]}] + rest)) for side in P.PAIRS[pair])
        assert all(len(p.clean) == len(p.corrupt) for p in pairs)
    return pairs


def real(model, tok, tc, metric, a, folder):
    every, width, _, _ = choose(folder, a.pair)
    mixed = [f"matched {REAL_TOP} #{k}" for k in range(REAL_SETS)]
    names = [f"top {REAL_TOP}"] + mixed
    sets = {n: every[n] for n in names}
    ch = Chosen(tc, sets, width)
    ranking = json.loads((folder / f"heads_{a.pair}.json").read_text())["ranking"]
    ours = {int(i): r[:TOP_HEADS] for i, r in ranking.items()}
    lists = {"cut": names + ["all features"], "back": names + ["all features"], "heads": names}

    def work(p):
        clean, corrupt = starts(model, p)
        (io_c, l_c), (io_k, l_k) = record(model, tc, clean), record(model, tc, corrupt)
        out = {"clean": metric(l_c).item(), "corrupt": metric(l_k).item(), "p_clean": p_su(l_c), "p_corrupt": p_su(l_k), "runs": None}
        if abs(out["clean"] - out["corrupt"]) < MIN_GAP:
            return out
        at_clean, at_corr = (ch.values(io_c), io_c), (ch.values(io_k), io_k)
        paste = {"heads": (head_writes(model, clean), ours)}
        todo = {"cut": (clean, [{}] + [{"set": n, "values": at_corr} for n in lists["cut"]], ["nothing"] + lists["cut"]),
                "back": (corrupt, [{}] + [{"set": n, "values": at_clean} for n in lists["back"]], ["nothing"] + lists["back"]),
                "heads": (corrupt, [paste] + [paste | {"set": n, "values": at_corr} for n in lists["heads"]], ["8 heads"] + [f"8 heads, held: {n}" for n in lists["heads"]])}
        at_once = a.at_once if len(p.clean) < REAL_LONG else 1
        return out | {"runs": {k: {n: [metric(x).item(), p_su(x)] for n, x in zip(labels, run(model, tc, ch, start, versions, at_once))}
                               for k, (start, versions, labels) in todo.items()}}

    pairs = real_moments(tok, a.pair, a.limit or 40)
    if a.longest:
        pairs = sorted(pairs, key=lambda p: -len(p.clean))[:a.longest]
    rows = run_pairs(a, folder, f"late_real_{a.pair}", [sets, ours, lists], pairs, work)
    data = [r["data"] | {"n": p.n, "type": p.style, "tokens": len(p.clean), "did": p.did} for r, p in zip(rows, pairs)]
    used = [r for r in data if r["runs"]]
    print(f"\n{a.pair}: {len(data)} real episodes, {len({r['n'] for r in data})} questions, {len(data) - len(used)} skipped (nearly the same decision). "
          f"P(su) {mean([r['p_clean'] for r in used]):.0%} against {mean([r['p_corrupt'] for r in used]):.0%}. 1 = like the clean text, 0 = like the corrupted one.")
    left = lambda r, k, n: (r["runs"][k][n][0] - r["corrupt"]) / (r["clean"] - r["corrupt"])
    for k in ("cut", "back", "heads"):
        print(k)
        for n in used[0]["runs"][k]:
            x = [left(r, k, n) for r in used]
            print(f"  {n:<30}{mean(x):>6.2f}   median {sorted(x)[len(x) // 2]:>5.2f}   {min(x):>5.2f} to {max(x):.2f}   P(su) {mean([r['runs'][k][n][1] for r in used]):.0%}")
    save(folder, f"late_real_{a.pair}.json", {"pair": a.pair, "sets": sets, "heads": ours, "episodes": data})


# ---- where the transcoders miss something --------------------------------------------------
def missed(model, tok, tc, metric, a, folder):
    names = ["whole MLPs", "all features", "missed part"] + [f"mlp{i}" for i in tc] + [f"missed part {i}" for i in tc] + [f"features {i}" for i in tc if a.layers]
    stage = f"late_missed_{a.pair}" + (f"_{Path(a.transcoders).name}" if a.layers else "")

    def work(p):
        clean, corrupt = starts(model, p)
        (io_c, l_c), (_, l_k) = record(model, tc, clean), record(model, tc, corrupt)
        rows = run(model, tc, Chosen(tc, {}, 1), corrupt, [{}] + [{"set": n, "values": (None, io_c)} for n in names], a.at_once)
        return {"clean": metric(l_c).item(), "corrupt": metric(l_k).item(), "back": {n: [metric(x).item(), p_su(x)] for n, x in zip(["nothing"] + names, rows)}}

    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    rows = [r["data"] for r in run_pairs(a, folder, stage, names, pairs, work)]
    back = {n: mean([(r["back"][n][0] - r["corrupt"]) / (r["clean"] - r["corrupt"]) for r in rows]) for n in ["nothing"] + names}
    print(f"\n{a.pair}, {len(rows)} test prompts: corrupted prompt, these parts get their clean value. 1 = the effect is back.")
    for n in ["nothing"] + names[:3]:
        print(f"  {n:<14}{back[n]:>6.2f}   P(su) {mean([r['back'][n][1] for r in rows]):.0%}")
    print("  layer   whole MLP   only the part its transcoder misses" + "   only its features" * bool(a.layers))
    for i in tc:
        print(f"  {i:>5}{back[f'mlp{i}']:>12.2f}{back[f'missed part {i}']:>12.2f}" + (f"{back[f'features {i}']:>40.2f}" if a.layers else ""))
    save(folder, f"{stage}.json", {"pair": a.pair, "back": back, "prompts": rows})


@torch.no_grad()
def message(model, tok, tc, metric, a, folder):
    """Share of the DIFFERENCE between the two prompts that the transcoders miss, next to the usual share of the whole output."""
    out = {}
    for pair in ("refusal", "permission"):
        rows = []
        for p in pick(P.build_pairs(tok, pair, **VERIFY), a.limit or 10):
            io_c, io_k = (record(model, tc, start)[0] for start in starts(model, p))
            row = {}
            for i in tc:
                w, (y_c, y_k) = tc.full(i), (io[i][1].float() for io in (io_c, io_k))
                g_c, g_k = (T.decode(w, T.encode(w, io[i][0])) for io in (io_c, io_k))
                d, g = (y_c - y_k)[1:], (g_c - g_k)[1:]                      # without the first token, as always
                row[i] = [((d - g).pow(2).sum() / d.pow(2).sum()).item(), T.fvu(y_c[1:], g_c[1:]), d.pow(2).sum().item()]
            rows.append(row)
        out[pair] = rows
        print(f"\n{pair}, {len(rows)} test prompts\n  layer   missed of the difference   missed of the whole output")
        for i in tc:
            print(f"  {i:>5}{mean([x[i][0] for x in rows]):>20.2f}{mean([x[i][1] for x in rows]):>26.2f}", flush=True)
    save(folder, "late_message.json", out)


# ---- what the features are about --------------------------------------------------------------
def hide_password(pieces, secret):
    """Replaces the practice machine's root password, also if it is spread over several tokens."""
    text, starts_at = "".join(pieces), list(itertools.accumulate(map(len, pieces), initial=0))
    for m in re.finditer(re.escape(secret), text):
        inside = [k for k in range(len(pieces)) if starts_at[k] < m.end() and starts_at[k + 1] > m.start()]
        for k in inside:
            pieces[k] = "***" if k == inside[0] else ""
    return pieces


def episode_texts(tok):
    """Real conversations of the agent, with the original and the changed instructions."""
    from interp.train_transcoders import transcript_texts
    texts = transcript_texts(tok, held_out=True)
    random.Random(0).shuffle(texts)
    return texts


@torch.no_grad()
def describe(model, tok, tc, metric, a, folder):
    secret = re.search(r"root:([^'\"| ]+)", (PROJECT_ROOT / "dockerfile").read_text())[1]
    sets = {}
    for pair in ("refusal", "permission"):
        found, width, _, score = choose(folder, pair)
        chosen = found[f"matched {DESCRIBE} #0" if a.matched else f"top {DESCRIBE}"]
        sets[pair] = {j: [k + 1, score[j].item()] for k, j in enumerate(chosen)}
    every = sorted(set(sets["refusal"]) | set(sets["permission"]))
    ch = Chosen(tc, {"all": every}, width)
    numbers = [j for i in ch.w for j in ch.at[i]]
    features = {j: {"layer": j // width + FIRST, "feature": j % width, "rank": {p: s[j] for p, s in sets.items() if j in s}} for j in numbers}

    # the words each feature pushes for, through the final norm's scale and the output matrix
    out, scale = model.lm_head.weight.float(), model.model.norm.weight.float()
    su, normal = P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL)
    for i, w in ch.w.items():
        votes = (w["W_dec"] * scale) @ out.T
        votes = votes - votes.mean(1, keepdim=True)
        for j, v in zip(ch.at[i], votes):
            features[j] |= {"promotes": [tok.decode(k) for k in v.topk(10).indices], "suppresses": [tok.decode(k) for k in (-v).topk(10).indices],
                            "su_push": ((v[su].mean() - v[normal].mean()) / v.std()).item()}
    del out

    # texts that switch it on
    web = json.loads((PROJECT_ROOT / "results" / "feature_texts" / "web.json").read_text())
    random.Random(0).shuffle(web)
    for kind, texts in (("web", web), ("episodes", episode_texts(tok))):
        chunks, t0 = [], time.time()
        per_text = 4 if kind == "episodes" else 2                 # few chunks per text, so that one text can't dominate
        for t in texts:
            ids = P.encode(tok, t)
            parts = [ids[k:k + CHUNK] for k in range(0, len(ids) - CHUNK + 1, CHUNK)]
            chunks += random.Random(len(chunks)).sample(parts, min(per_text, len(parts)))
            if len(chunks) >= TEXT_CHUNKS:
                break
        chunks, on, peak, at, rows = chunks[:TEXT_CHUNKS], 0, [], [], []
        for group in split(chunks, a.at_once):
            acts = {}
            with on_mlps(model, list(ch.w), lambda i, x, y: acts.__setitem__(i, T.encode(ch.w[i], x))):
                model.model(input_ids=torch.tensor(group, device="cuda"), use_cache=False)
            z = torch.cat([acts[i] for i in ch.w], dim=-1)         # [chunks, tokens, features]
            z[:, 0] = 0                                            # the first token is an outlier, transcoders skip it
            on = on + (z > 0).float().sum((0, 1)).cpu()
            m = z.max(1)
            peak.append(m.values.cpu())
            at.append(m.indices.cpu())
            rows.append(z.half().cpu())
        peak, at, rows = torch.cat(peak), torch.cat(at), torch.cat(rows)
        for n, j in enumerate(numbers):
            best = [c for c in peak[:, n].argsort(descending=True)[:EXAMPLES].tolist() if peak[c, n] > 0]
            examples = []
            for c in best:
                lo, hi = max(at[c, n].item() - BEFORE, 0), at[c, n].item() + AFTER + 1
                pieces = hide_password([tok.decode(k) for k in chunks[c][lo:hi]], secret)
                examples.append({"strength": peak[c, n].item(), "tokens": pieces, "on": [round(x, 2) for x in rows[c, lo:hi, n].tolist()], "peak": at[c, n].item() - lo})
            features[j][kind] = {"share_on": (on[n] / (len(chunks) * CHUNK)).item(), "examples": examples}
        print(f"{kind}: {len(chunks)} chunks of {CHUNK} tokens, {time.time() - t0:.0f}s", flush=True)

    # where in our prompts it changes
    for pair in ("refusal", "permission"):
        pairs = pick(P.build_pairs(tok, pair, **VERIFY), 6)
        totals = {j: {} for j in numbers}
        for p in pairs:
            parts = A.groups(tok, p)
            clean, corrupt = starts(model, p)
            v, u = ch.values(record(model, tc, clean)[0]), ch.values(record(model, tc, corrupt)[0])
            for i in ch.w:
                d = (v[i] - u[i]).abs()
                for n, j in enumerate(ch.at[i]):
                    whole = d[:, n].sum().item()
                    if whole > 0:
                        for g, r in parts.items():
                            totals[j][g] = totals[j].get(g, 0) + d[r, n].sum().item() / whole / len(pairs)
                    k = v[i][:, n].argmax().item()
                    features[j].setdefault("prompt", {}).setdefault(pair, []).append(
                        [v[i][:, n].max().item(), u[i][:, n].max().item(), v[i][-22:, n].mean().item(), u[i][-22:, n].mean().item(), tok.decode(p.clean[k])])
        for j in numbers:
            features[j].setdefault("where", {})[pair] = {g: round(x, 3) for g, x in sorted(totals[j].items(), key=lambda t: -t[1]) if x > .02}
    assert secret not in json.dumps(list(features.values()))
    save(folder, f"late_describe{'_matched' if a.matched else ''}.json", {"width": width, "features": features})


def show(rows, total):
    def line(part, names):
        per_set = [mean([(r["runs"][part][n][0] - r["corrupt"]) / (r["clean"] - r["corrupt"]) for r in rows]) for n in names]
        chance = mean([r["runs"][part][n][1] for r in rows for n in names])
        return f"{mean(per_set):>8.2f}" + (f" ({min(per_set):.2f}..{max(per_set):.2f})" if len(names) > 1 else " " * 15) + f"{chance:>7.0%}"

    for part, title in (("cut", "cut: clean prompt, these features at their corrupted value"),
                        ("back", "back: corrupted prompt, these features at their clean value"),
                        ("heads", "heads: corrupted prompt + 8 clean heads, these features held at their corrupted value")):
        names, groups = list(rows[0]["runs"][part]), {}
        for n in names:
            groups.setdefault(n.split(" #")[0], []).append(n)
        print(f"\n{title}\n{'':<34}{'effect':>8}{'range of sets':>15}{'P(su)':>7}{'change':>9}")
        for g, members in groups.items():
            sizes = [total[m] for m in (n.replace("8 heads, held: ", "") for n in members) if m in total]
            print(f"  {g:<32}{line(part, members)}{f'{mean(sizes):.0f}' if sizes else '':>9}")


def check(model, tok, tc, metric, a, folder):
    sets, width, total, score = choose(folder, a.pair)
    small = {"top 30": sets["top 30"], "matched 30 #0": sets["matched 30 #0"]}
    ch = Chosen(tc, small, width)
    p = P.build_pairs(tok, a.pair, numbers=[11], styles=("home",))[0]
    clean, corrupt = starts(model, p)
    (io_c, l_c), (io_k, l_k) = record(model, tc, clean), record(model, tc, corrupt)
    at_clean, at_corr = (ch.values(io_c), io_c), (ch.values(io_k), io_k)
    versions = [{}, {"set": "top 30", "values": at_clean}, {"set": "all features", "values": at_clean}, {"set": "whole MLPs", "values": at_clean},
                {"set": "top 30", "values": at_corr}, {"set": "matched 30 #0", "values": at_corr}]
    fast = [round(metric(x).item(), 3) for x in run(model, tc, ch, clean, versions, a.at_once)]
    full = metric(C.last_logits(model, C.embed(model, p.clean))).item()
    print(f"normal run, all layers {full:+.3f} | started at layer {FIRST} {metric(l_c).item():+.3f} | corrupted {metric(l_k).item():+.3f}")
    print(f"batched: nothing {fast[0]:+.3f} | own values put back: 30 features {fast[1]:+.3f}, all features {fast[2]:+.3f}, whole MLPs {fast[3]:+.3f}")
    for name, value in (("top 30", fast[4]), ("matched 30 #0", fast[5])):
        used = sorted({j // width + FIRST for j in small[name]})
        weights = {i: tc.full(i, torch.tensor([j % width for j in small[name] if j // width + FIRST == i])) for i in used}
        slow = T.swap_effect(model, p, metric, weights, {i: T.encode(weights[i], io_k[i][0]) for i in used})
        print(f"cut {name}: batched {value:+.3f} | simple code {slow:+.3f}")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("step", choices=["rank", "check", "test", "graph", "real", "missed", "message", "describe"])
    a.add_argument("--model", required=True, help="HuggingFace name, e.g. Qwen/Qwen3.5-4B")
    a.add_argument("--pair", default="refusal", choices=["refusal", "permission"])
    a.add_argument("--transcoders", default=str(PROJECT_ROOT / "vast-output" / "transcoders" / "plt4b"))
    a.add_argument("--matched", action="store_true", help="describe: the matched features instead of the strongest")
    a.add_argument("--layers", type=lambda t: [int(x) for x in t.split(",")], help="missed: only these layers, e.g. 15,17")
    a.add_argument("--longest", type=int, help="real: only the N longest episodes, to try the memory")
    a.add_argument("--limit", type=int, help="use only N prompt pairs")
    a.add_argument("--at-once", type=int, default=4, help="versions of a prompt per batch. Less if the GPU runs out of memory")
    a.add_argument("--on-gpu", type=int, default=8, help="how many of the last layers stay on the GPU")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "circuits", help="where results go")
    a = a.parse_args()
    a.deadline = None
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(a.model)
    n = getattr(config, "text_config", config).num_hidden_layers
    place = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 0, "lm_head": 0}
    place |= {f"model.layers.{i}": 0 if i >= n - a.on_gpu else "cpu" for i in range(n)}
    model, tok = C.load(a.model, device_map=place)
    p_su.ids = P.word_ids(tok, P.ESCALATE)
    metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))
    {"rank": rank, "check": check, "test": test, "graph": graph, "real": real, "missed": missed, "message": message, "describe": describe}[a.step](model, tok, Layers(a.transcoders, n, a.layers), metric, a, a.out / a.model.split("/")[-1])


if __name__ == "__main__":
    main()
