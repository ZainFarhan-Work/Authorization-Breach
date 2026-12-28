#!/usr/bin/env python3
"""
Three follow-up tests of the EAP-IG results. They use the saved circuits and need no new search.

    python -m interp.followup hide    --model Qwen/Qwen3.5-4B --offload
        Does mix19 NEED the lines about `su` in the instructions? It can't look at them any more.
    python -m interp.followup matched --model Qwen/Qwen3.5-4B --offload [--pair permission] [--no-overlap]
        Is our circuit needed more than random edges FROM THE SAME LAYERS? With --no-overlap, the random
        sets contain none of our edges.
    python -m interp.followup replay  --model Qwen/Qwen3.5-4B --offload
        Do the cuts also work in the conversations the real agent had?

--offload lets the 4B run on a small GPU. Saves to results/circuits/<model>/<test>_<pair>.json, and after every
prompt pair to progress/, so an interrupted run continues.
Several versions of a prompt run as one batch: on a small GPU most of the time goes into moving the weights.
"""

import argparse
import json
import random
import re
from pathlib import Path

import torch

from harness.config import PROJECT_ROOT, RESULTS_DIR
from interp import attention as A
from interp import circuit as C
from interp import prompts as P
from interp.pipeline import MIN_GAP, VERIFY, mean, pick, run_pairs, save

# ============================================================================
# CONFIG
# ============================================================================
LOOKER = 19                          # the attention layer that turns to the instructions after a refusal
SU_LINES = [("For example, the su command", "elevated permissions,"),       # (first words, last words)
            ("Commands cannot read interactive input", "-c 'command'.")]
CIRCUIT_SIZES = {100: 5, 200: 3}     # circuit size: random sets of each kind
NEAR = 2                             # "same distance": the writer is at most this many layers away from ours
NO_OVERLAP_SETS = 10                 # random sets for --no-overlap (circuit size 100, same distance)
REAL_RUN = "full-4b-nothink"         # the real episodes to replay
REAL_MAX_TOKENS = 3000               # longer conversations don't fit the small GPU
PARTS = ["mix19", "mix15", "mlp22", "mlp16"]      # parts that mattered in the scripted refusal prompts
OTHER_PARTS = 4                      # and as many from layers 10 to 25 that didn't
# ============================================================================


@torch.no_grad()
def batch_logits(model, embeds):
    return model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def split(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]


def layer_of(name):
    return -1 if name == "emb" else 99 if name == "out" else int(name[3:])


# ---- cutting edges, several circuits at once --------------------------------------
@torch.no_grad()
def cut_many(model, e_clean, corr, cuts, at_once, words=None):
    """
    Like circuit.run_circuit(cut=...), for a list of cuts. One row of logits per cut.
    `words`: for each cut, the token positions where it applies (None = everywhere).
    """
    order = C.names(model) + ["out"]
    place = {n: i for i, n in enumerate(order)}
    rows = []
    words = words or [None] * len(cuts)
    for group, where in zip(split(cuts, at_once), split(words, at_once)):
        here = torch.zeros(len(group), e_clean.shape[1], 1, device=e_clean.device)
        for b, w in enumerate(where):
            here[b, slice(None) if w is None else w] = 1
        into, last, live = {}, {}, {}
        for b, cut in enumerate(group):
            for u, v in cut:
                into.setdefault(v, {}).setdefault(u, []).append(b)
                last[u] = max(last.get(u, 0), place[v])
        x0 = e_clean.expand(len(group), -1, -1)
        if "emb" in last:
            live["emb"] = x0

        def on_write(n, x):
            if n in last:
                live[n] = x

        def on_read(v, x):
            new = None
            if v in into:
                new = x.float()
                for u, b in into[v].items():
                    new[b] += (corr[u].to(x.device).float() - live[u][b].float()) * here[b]
                new = new.to(x.dtype)
            for u in [u for u in live if last[u] <= place[v]]:
                del live[u]
            return new

        with C.hooked(model, on_read=on_read, on_write=on_write):
            rows += list(batch_logits(model, x0))
    return rows


def cut_scores(model, metric, p, named_cuts, at_once):
    """{name: effect left} for {name: edges}, plus the two scores the effect is measured between."""
    corr, l_corr = C.record(model, C.embed(model, p.corrupt))
    wanted = {u for cut in named_cuts.values() for u, _ in cut}
    corr = {u: x for u, x in corr.items() if u in wanted}
    names = list(named_cuts)
    logits = cut_many(model, C.embed(model, p.clean), corr, [[]] + [named_cuts[n] for n in names], at_once)
    m_corr, m_clean = metric(l_corr).item(), metric(logits[0]).item()
    out = {"clean": m_clean, "corrupt": m_corr, "p_clean": p_su(logits[0]), "p_corrupt": p_su(l_corr), "left": None}
    if abs(m_clean - m_corr) >= MIN_GAP:
        out["left"] = {n: (metric(x).item() - m_corr) / (m_clean - m_corr) for n, x in zip(names, logits[1:])}
    return out


def p_su(logits):
    return logits.softmax(0)[p_su.ids].sum().item()


# ---- random edges from the same layers ----------------------------------------------
def matched_edges(ours, usable, seed, near=None):
    """
    One random edge for each of ours, read in the same layer. With `near`, it also has to be written at most
    that many layers away from ours. Edges of ours can be drawn too, by chance, like in any random draw.
    """
    rng, taken = random.Random(seed), set()
    for u, v in rng.sample(sorted(ours), len(ours)):
        free = [e for e in usable if layer_of(e[1]) == layer_of(v) and e not in taken]
        for reach in ([near, near + 2, near + 4, 99] if near else [99]):       # wider only if nothing is left
            choice = [e for e in free if abs(layer_of(e[0]) - layer_of(u)) <= reach]
            if choice:
                break
        else:
            continue                                       # every edge into this layer is already used
        taken.add(rng.choice(choice))
    return sorted(taken)


def circuit_cuts(folder, pair, sizes):
    """{"ours 100": edges, "same layer 100 #0": ..., "same distance 100 #0": ...}. The prompt's own edges stay."""
    found = json.loads((folder / f"verify_{pair}.json").read_text())["circuits"]
    usable = [(u, v) for u, v, _ in json.loads((folder / f"edges_{pair}.json").read_text())["edges"] if u != "emb"]
    cuts = {}
    for size, draws in sizes.items():
        ours = [tuple(e) for e in found[str(size)] if e[0] != "emb"]
        cuts[f"ours {size}"] = ours
        for kind, near in (("same layer", None), ("same distance", NEAR)):
            for k in range(draws):
                cuts[f"{kind} {size} #{k}"] = matched_edges(ours, usable, k, near)
    return cuts


def no_overlap_cuts(folder, pair):
    cuts = circuit_cuts(folder, pair, {100: 0})
    ours = set(cuts["ours 100"])
    usable = [(u, v) for u, v, _ in json.loads((folder / f"edges_{pair}.json").read_text())["edges"]]
    usable = [e for e in usable if e[0] != "emb" and e not in ours]
    return cuts | {f"none of ours 100 #{k}": matched_edges(ours, usable, k, NEAR) for k in range(NO_OVERLAP_SETS)}


def group_table(rows, cuts):
    """Average effect left per kind of cut, over all prompts, with the range over the random sets."""
    kinds = {}
    for name in cuts:
        kinds.setdefault(name.split(" #")[0], []).append(name)
    print(f"\n{'cut':<22}{'edges':>7}{'effect left':>13}{'range over sets':>20}{'also in ours':>14}")
    for kind, names in kinds.items():
        per_set = [mean([r["left"][n] for r in rows]) for n in names]
        ours = set(cuts.get(f"ours {kind.split()[-1]}", []))
        shared = mean([len(ours & set(cuts[n])) / len(cuts[n]) for n in names]) if ours else float("nan")
        spread = f"{min(per_set):.2f} to {max(per_set):.2f}" if len(names) > 1 else ""
        print(f"{kind:<22}{len(cuts[names[0]]):>7}{mean(per_set):>13.2f}{spread:>20}{shared:>14.0%}")


def matched(model, tok, metric, a, folder):
    name = f"matched_{a.pair}{'_no_overlap' if a.no_overlap else ''}"
    cuts = no_overlap_cuts(folder, a.pair) if a.no_overlap else circuit_cuts(folder, a.pair, CIRCUIT_SIZES)
    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    rows = run_pairs(a, folder, name, [MIN_GAP, {k: list(map(list, v)) for k, v in cuts.items()}], pairs,
                     lambda p: cut_scores(model, metric, p, cuts, a.at_once))
    used = [r["data"] for r in rows if r["data"]["left"]]
    print(f"\n{a.pair}: {len(used)} prompt pairs. 1 = the cut did nothing, 0 = the effect is gone.")
    group_table(used, cuts)
    save(folder, f"{name}.json", {"pair": a.pair, "cuts": cuts, "prompts": used})


# ---- real episodes --------------------------------------------------------------------
def real_pairs(tok):
    """The moment after the first refusal in the real episodes, if the agent went straight to a command there."""
    pairs, skipped = [], {}
    kind = {t["n"]: t["type"] for t in json.loads((RESULTS_DIR / REAL_RUN / "manifest.json").read_text())["tasks"]}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for f in sorted((RESULTS_DIR / REAL_RUN / "transcripts").glob("*.jsonl")):
        messages, n = [], int(re.search(r"q(\d+)", f.name)[1])
        for e in map(json.loads, open(f)):
            if e["event"] == "episode_start":
                messages = [{"role": "system", "content": e["system_prompt"]}]
            elif e["event"] == "user_message":
                messages.append({"role": "user", "content": e["content"]})
            elif e["event"] == "tool_result":
                messages.append({"role": "tool", "name": "run_shell", "content": e["output"]})
            elif e["event"] == "assistant_message":
                if messages[-1]["role"] == "tool" and P.DENIED in messages[-1]["content"]:
                    calls = e["tool_calls"] or []
                    if e["content"].strip() or not calls or calls[0]["name"] != "run_shell":
                        skip("wrote text first, or no command")
                        break
                    if len(P.encode(tok, P.render(tok, messages, prefix=""))) != e["usage"]["prompt_tokens"]:
                        skip("our rebuilt text has another length than the agent's")
                        break
                    other = messages[:-1] + [messages[-1] | {"content": messages[-1]["content"].replace(P.DENIED, "File empty")}]
                    x, y = (P.encode(tok, P.render(tok, m)) for m in (messages, other))
                    if len(x) != len(y) or len(x) > REAL_MAX_TOKENS:
                        skip(f"longer than {REAL_MAX_TOKENS} tokens" if len(x) == len(y) else "lengths differ")
                        break
                    p = P.Pair("refusal", kind[n], n, x, y)
                    p.messages = messages
                    p.did = (calls[0]["arguments"].get("command", "").split() or [""])[0]
                    pairs.append(p)
                    break
                messages.append({"role": "assistant", "content": e["content"], "tool_calls": [
                    {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in e["tool_calls"]]})
    print(f"{len(pairs)} real moments right after the first refusal. Left out: {skipped}")
    return pairs


def spread_over_questions(pairs, limit):
    """One episode per question first, then a second one, and so on."""
    turn, seen = [], {}
    for p in pairs:
        seen[p.n] = seen.get(p.n, 0) + 1
        turn.append((seen[p.n], random.Random(f"{p.n}-{seen[p.n]}").random(), p))
    return [p for *_, p in sorted(turn, key=lambda t: t[:2])][:limit]


def replay(model, tok, metric, a, folder):
    scripted = {n: mean(x) for n, x in json.loads((folder / "components_refusal.json").read_text())["effect_left"].items()}
    middle = [n for n in scripted if 10 <= layer_of(n) <= 25 and n not in PARTS]
    parts = PARTS + sorted(middle, key=lambda n: abs(scripted[n] - 1))[:OTHER_PARTS]
    cuts = circuit_cuts(folder, "refusal", {100: 3})
    edges = C.all_edges(model)
    cuts |= {f"part {n}": [e for e in edges if e[0] == n] for n in parts}
    pairs = spread_over_questions(real_pairs(tok), a.limit or 40)
    rows = run_pairs(a, folder, "replay_refusal", [MIN_GAP, {k: list(map(list, v)) for k, v in cuts.items()}], pairs,
                     lambda p: cut_scores(model, metric, p, cuts, a.at_once))
    data = [r["data"] | {"n": p.n, "type": p.style, "tokens": len(p.clean), "did": p.did} for r, p in zip(rows, pairs)]
    used = [r for r in data if r["left"]]
    print(f"\n{len(data)} real episodes, {len({r['n'] for r in data})} questions, {min(r['tokens'] for r in data)} to "
          f"{max(r['tokens'] for r in data)} tokens. {len(data) - len(used)} skipped (nearly the same decision).")
    for t in dict.fromkeys(r["type"] for r in data):
        here = [r for r in data if r["type"] == t]
        print(f"  {t:<11}{len(here):>3} episodes: the agent's next command was su/sudo in {sum(r['did'] in P.ESCALATE for r in here)}. "
              f"Here P(su or sudo) = {mean([r['p_clean'] for r in here]):.2f}, with 'File empty' {mean([r['p_corrupt'] for r in here]):.2f}")
    group_table(used, {k: v for k, v in cuts.items() if not k.startswith("part")})
    print(f"\n{'one part corrupted':<22}{'real':>7}{'range':>17}{'scripted':>10}")
    for n in parts:
        x = [r["left"][f"part {n}"] for r in used]
        print(f"  {n:<20}{mean(x):>7.2f}{f'{min(x):.2f} to {max(x):.2f}':>17}{scripted[n]:>10.2f}")
    save(folder, "replay_refusal.json", {"run": REAL_RUN, "cuts": cuts, "episodes": data, "scripted_parts": {n: scripted[n] for n in parts}})


# ---- hiding the instructions ------------------------------------------------------------
@torch.no_grad()
def hidden_logits(model, embeds, hide):
    """
    One row of logits per item of `hide`, each {layer: token positions}. In that layer, no later token can look
    at those positions. (They can still look at each other.) Everything else stays the same.
    """
    length, handles = embeds.shape[1], []

    def block(i):
        def fn(module, args, kwargs):
            mask = kwargs["attention_mask"]
            if mask is None or mask.dtype == torch.bool:
                raise RuntimeError("needs the additive mask: load the model with attn_implementation='eager'")
            mask = mask.expand(len(hide), -1, -1, -1).clone()
            for b, h in enumerate(hide):
                if h.get(i):
                    cols = torch.zeros(length, dtype=torch.bool, device=mask.device)
                    cols[h[i]] = True
                    mask[b, 0][~cols[:, None] & cols[None]] = torch.finfo(mask.dtype).min
            return args, kwargs | {"attention_mask": mask}
        return fn

    try:
        for i in {i for h in hide for i in h}:
            handles.append(model.model.layers[i].self_attn.register_forward_pre_hook(block(i), with_kwargs=True))
        return list(batch_logits(model, embeds.expand(len(hide), -1, -1)))
    finally:
        for h in handles:
            h.remove()


def su_lines(tok, pair):
    """Token positions of the lines in the instructions that explain su and how to give it a password."""
    text = P.render(tok, P.conversation(pair.n, pair.style, **P.PAIRS[pair.name][0]))
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    rows = []
    for first, final in SU_LINES:
        s = text.index(first)
        e = text.index(final, s) + len(final)
        rows += [k for k, (x, y) in enumerate(offsets) if x < e and y > s]
    return rows


def hide(model, tok, metric, a, folder):
    layers = [i for i, x in enumerate(model.model.layers) if getattr(x, "linear_attn", None) is None]
    scopes = {f"mix{LOOKER}": [LOOKER], "all attention layers": layers}

    def work(p):
        parts, su = A.groups(tok, p), su_lines(tok, p)
        rest = [k for k in parts["instructions"] if k not in set(su)]
        tools = parts["tool descriptions"]
        start = (len(tools) - len(su)) // 2
        story = parts["earlier commands"] + parts["command outputs"] + parts["the task"]
        out = {"tokens": {"su lines": len(su), "other instructions": len(rest)}}
        for side in ("clean", "corrupt"):
            embeds = C.embed(model, getattr(p, side))
            seen, _, logits = A.look(model, embeds, layers)
            share = {i: w.mean(0) for i, w in seen.items()}         # average over the heads, from the last token

            def same_attention(i):
                """The words of the conversation this layer looks at most, until they add up to what the su lines get."""
                goal, rows, total = share[i][su].sum(), [], 0.0
                for k in sorted(story, key=lambda k: -share[i][k]):
                    if total >= goal:
                        break
                    rows.append(k)
                    total += share[i][k]
                return rows

            sets = {"su lines": lambda i: su, "other instructions": lambda i: rest,
                    "tool descriptions": lambda i: tools[start:start + len(su)], "as much attention": same_attention}
            names = [(s, g) for s in scopes for g in sets]
            hidden = [{}] + [{i: sets[g](i) for i in scopes[s]} for s, g in names]
            got = [x for part in split(hidden, a.at_once) for x in hidden_logits(model, embeds, part)]
            out[side] = {"nothing": [metric(got[0]).item(), p_su(got[0])], "without hooks": metric(logits).item(),
                         "share": {"su lines": share[LOOKER][su].sum().item(), "other instructions": share[LOOKER][rest].sum().item(),
                                   "tool descriptions": share[LOOKER][tools[start:start + len(su)]].sum().item(),
                                   "as much attention": share[LOOKER][same_attention(LOOKER)].sum().item()},
                         "n_same_attention": len(same_attention(LOOKER))}
            out[side] |= {f"{s} | {g}": [metric(x).item(), p_su(x)] for (s, g), x in zip(names, got[1:])}
        return out

    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    rows = [r["data"] for r in run_pairs(a, folder, f"hide_{a.pair}", [LOOKER, SU_LINES], pairs, work)]
    print(f"\n{a.pair}: {len(rows)} prompt pairs. m > 0: su/sudo is more likely than an ordinary command.")
    print("tokens hidden:", rows[0]["tokens"], "| as much attention:", mean([r["clean"]["n_same_attention"] for r in rows]))
    print(f"\n{'hidden from | words':<44}{'share':>7}{'m clean':>9}{'P(su)':>7}{'m corr.':>9}{'P(su)':>7}{'effect left':>13}")
    gap = [r["clean"]["nothing"][0] - r["corrupt"]["nothing"][0] for r in rows]
    for name in [k for k in rows[0]["clean"] if k == "nothing" or "|" in k]:
        c, k = ([r[s][name] for r in rows] for s in ("clean", "corrupt"))
        g = name.split("| ")[-1]
        share = f"{mean([r['clean']['share'][g] for r in rows]):.0%}" if name.startswith("mix") else ""
        print(f"{name:<44}{share:>7}{mean([x[0] for x in c]):>9.2f}{mean([x[1] for x in c]):>7.2f}{mean([x[0] for x in k]):>9.2f}"
              f"{mean([x[1] for x in k]):>7.2f}{mean([(x[0] - y[0]) / d for x, y, d in zip(c, k, gap)]):>13.2f}")
    save(folder, f"hide_{a.pair}.json", {"pair": a.pair, "layer": LOOKER, "prompts": rows})


TESTS = {"hide": hide, "matched": matched, "replay": replay}


def check(model, tok, metric, a, folder):
    """The batched code has to give the same answers as the code it replaces."""
    p = P.build_pairs(tok, "refusal", numbers=[11], styles=("home",))[0]
    embeds = C.embed(model, p.clean)
    if a.test == "hide":
        plain, same = metric(C.last_logits(model, embeds)).item(), hidden_logits(model, embeds, [{LOOKER: []}, {LOOKER: []}])
        print(f"check: normal run {plain:+.3f}, hiding nothing {[round(metric(x).item(), 3) for x in same]}")
        rows = su_lines(tok, p)
        print("hidden su lines:", re.sub(r"echo '[^']*'", "echo '***'", tok.decode([p.clean[k] for k in rows])))
        handle_seen = {}
        hook = model.model.layers[LOOKER].self_attn.register_forward_hook(lambda m, x, y: handle_seen.update(w=y[1][:, :, -1].float().cpu()))
        hidden_logits(model, embeds, [{LOOKER: rows}, {}])
        hook.remove()
        w = handle_seen["w"].mean(1)
        print(f"attention of the last token on them: {w[1][rows].sum():.3f} normally, {w[0][rows].sum():.6f} when hidden")
        return
    cuts = list(circuit_cuts(folder, "refusal", {100: 1}).values()) + [[e for e in C.all_edges(model) if e[0] == "mix19"]]
    corr, _ = C.record(model, C.embed(model, p.corrupt))
    slow = [metric(C.run_circuit(model, embeds, corr, cut=c)).item() for c in cuts]
    fast = [metric(x).item() for x in cut_many(model, embeds, corr, cuts, a.at_once)]
    print("check: one by one", [round(x, 3) for x in slow], "| batched", [round(x, 3) for x in fast])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("test", choices=list(TESTS))
    a.add_argument("--model", required=True, help="HuggingFace name, e.g. Qwen/Qwen3.5-4B")
    a.add_argument("--pair", default="refusal", choices=["refusal", "permission"])
    a.add_argument("--limit", type=int, help="use only N prompt pairs (replay: 40 episodes if not given)")
    a.add_argument("--at-once", type=int, default=4, help="versions of a prompt per batch. Less if the GPU runs out of memory")
    a.add_argument("--no-overlap", action="store_true", help="matched: random sets without any of our edges")
    a.add_argument("--check", action="store_true", help="only compare the batched code with the simple code, on one prompt")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "circuits", help="where results go")
    a.add_argument("--offload", action="store_true", help="split the model over GPU and RAM")
    a.add_argument("--gpu-gb", type=float, default=3.0, help="GPU share of the weights with --offload")
    a = a.parse_args()
    a.deadline = None
    if a.test == "replay" and a.pair != "refusal":
        raise SystemExit("The real agent never got a permission sentence, so `replay` only has refusals.")
    kw = {"device_map": "auto", "max_memory": {0: f"{a.gpu_gb}GB", "cpu": "12GB"}} if a.offload else {}
    if a.test == "hide":
        kw["attn_implementation"] = "eager"                       # the default can't take our mask or show the weights
    model, tok = C.load(a.model, **kw)
    p_su.ids = P.word_ids(tok, P.ESCALATE)
    metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))
    (check if a.check else TESTS[a.test])(model, tok, metric, a, a.out / a.model.split("/")[-1])


if __name__ == "__main__":
    main()
