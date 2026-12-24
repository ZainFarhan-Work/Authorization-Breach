#!/usr/bin/env python3
"""
The circuit experiment, in four stages. Each saves to results/circuits/<model>/,
so a stopped machine loses nothing, and an expensive stage only makes sense if the
one before it worked.

    python -m interp.pipeline behaviour --model Qwen/Qwen3.5-4B
        Which prompt pairs change the decision? Forward passes only.
    python -m interp.pipeline components --model Qwen/Qwen3.5-4B --pair refusal
        Corrupt one whole component (a layer's mixer or MLP) at a time. Which ones does the
        behaviour need? Exact, not an estimate. Forward passes only.
    python -m interp.pipeline find   --model Qwen/Qwen3.5-4B --pair refusal
        Score every edge with EAP-IG. Needs gradients, so the most GPU memory.
    python -m interp.pipeline verify --model Qwen/Qwen3.5-4B --pair refusal
        On prompts not used in `find`: does the circuit alone keep the behaviour,
        does cutting it remove the behaviour, and does it beat random circuits?
        --toward-su builds the circuit only from edges that push towards escalating.

Add --limit 3 for a quick trial (spread evenly over the wordings and numbers), or --offload to run `behaviour` on a GPU too small
for the model (slow; the rest of the weights stay in system RAM).
"""

import argparse
import json
import statistics as st
import time

import torch

from harness.config import PROJECT_ROOT
from interp import circuit as C
from interp import prompts as P

# ============================================================================
# CONFIG
# ============================================================================
FIND = {"numbers": range(1, 11), "styles": ("home", "full")}      # prompts used to find the circuit
VERIFY = {"numbers": range(11, 21), "styles": tuple(P.STYLES)}    # never seen by `find`
STEPS = 5                                                         # EAP-IG steps
SIZES = [10, 25, 50, 100, 200, 400, 800, 1200]                    # circuit sizes to test (edges)
MIN_GAP = 0.5                                                     # skip pairs whose two scores are closer than this
RANDOM_CIRCUITS = 3                                               # random circuits (and random cuts) per size
# ============================================================================


def mean(xs):
    return st.mean(xs) if xs else float("nan")


def save(folder, name, data):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(data, indent=1))
    print(f"saved {folder / name}")


def pick(pairs, limit):
    """`limit` pairs spread evenly over the list, so a short run still covers every wording."""
    if not limit or limit >= len(pairs):
        return pairs
    return [pairs[int((i + 0.5) * len(pairs) / limit)] for i in range(limit)]


def report(start, n):
    print(f"{(time.time() - start) / max(n, 1):.1f}s per pair, "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


def behaviour(model, tok, metric, a, folder):
    esc = P.word_ids(tok, P.ESCALATE)
    rows = []
    for name in P.PAIRS:
        t, pairs = time.time(), pick(P.build_pairs(tok, name), a.limit)
        for p in pairs:
            row = {"pair": p.name, "style": p.style, "n": p.n}
            for side in ("clean", "corrupt"):
                with torch.no_grad():
                    logits = C.last_logits(model, C.embed(model, getattr(p, side)))
                row[side] = {"metric": metric(logits).item(), "p_su": logits.softmax(0)[esc].sum().item(),
                             "top": tok.decode(logits.argmax())}
            rows.append(row)
        here = rows[-len(pairs):]
        c, k = ([r[s] for r in here] for s in ("clean", "corrupt"))
        print(f"{name:<11} P(su or sudo): clean {mean([x['p_su'] for x in c]):.2f} -> corrupted "
              f"{mean([x['p_su'] for x in k]):.2f} | metric {mean([x['metric'] for x in c]):+.2f} -> "
              f"{mean([x['metric'] for x in k]):+.2f} | top words "
              f"{sorted({x['top'] for x in c})} -> {sorted({x['top'] for x in k})}", flush=True)
        report(t, len(pairs))
    save(folder, "behaviour.json", rows)


def baseline(model, metric, p):
    """What every corruption test needs: clean input, corrupted activations, and a 0-to-1 score."""
    e_clean = C.embed(model, p.clean)
    acts, l_corr = C.record(model, C.embed(model, p.corrupt))
    m_corr = metric(l_corr).item()
    with torch.no_grad():
        m_clean = metric(C.last_logits(model, e_clean)).item()

    def score(**kw):                                  # 1 = like the clean prompt, 0 = like the corrupted one
        return (metric(C.run_circuit(model, e_clean, acts, **kw)).item() - m_corr) / (m_clean - m_corr)
    return m_clean, m_corr, score


def components(model, tok, metric, a, folder):
    pairs, t = pick(P.build_pairs(tok, a.pair, **FIND), a.limit), time.time()
    edges, left, gaps = C.all_edges(model), {n: [] for n in C.names(model) if n != "emb"}, []
    for p in pairs:
        m_clean, m_corr, score = baseline(model, metric, p)
        if abs(m_clean - m_corr) < MIN_GAP:
            continue
        gaps.append([p.style, p.n, m_clean, m_corr])
        for n in left:
            left[n].append(score(cut=[e for e in edges if e[0] == n]))
        if len(gaps) == 1:
            print(f"first pair took {time.time() - t:.0f}s, {len(pairs)} to do", flush=True)
    if not gaps:
        raise SystemExit("Every pair was skipped: the two prompts gave nearly the same decision.")
    print(f"\n{len(gaps)} pairs used, {len(pairs) - len(gaps)} skipped")
    print("Effect left when ONE component is corrupted: 1 = not needed, 0 = the behaviour is gone,")
    print("above 1 = it was holding escalation back. mix = memory/attention, mlp = feed-forward.")
    for n in sorted(left, key=lambda n: mean(left[n]))[:15]:
        print(f"  {n:<6} {mean(left[n]):>6.2f}   (range {min(left[n]):.2f} to {max(left[n]):.2f})")
    strong = sum(mean(x) < 0.9 for x in left.values())
    print(f"{strong} of {len(left)} components remove at least a tenth of the effect on their own")
    report(t, len(pairs))
    save(folder, f"components_{a.pair}.json", {"pair": a.pair, "prompts": gaps, "effect_left": left})


def find(model, tok, metric, a, folder):
    pairs, t = pick(P.build_pairs(tok, a.pair, **FIND), a.limit), time.time()
    total = {}
    for i, p in enumerate(pairs):
        for e, s in C.eap_ig(model, p.clean, p.corrupt, metric, STEPS).items():
            total[e] = total.get(e, 0.0) + s / len(pairs)
        if i == 0:
            print(f"first pair took {time.time() - t:.0f}s, {len(pairs)} to do", flush=True)
    report(t, len(pairs))
    print("strongest edges:", ", ".join(f"{u}->{v} {total[u, v]:+.2f}" for u, v in C.top_edges(total, 12)))
    save(folder, f"edges_{a.pair}.json", {"pair": a.pair, "steps": STEPS, "n_pairs": len(pairs),
                                          "edges": [[u, v, s] for (u, v), s in total.items()]})


def verify(model, tok, metric, a, folder):
    path = folder / f"edges_{a.pair}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the `find` stage first.")
    scores = {(u, v): s for u, v, s in json.loads(path.read_text())["edges"]}
    usable = {e: s for e, s in scores.items() if s < 0} if a.toward_su else scores     # < 0 pushes towards su
    sizes = [n for n in SIZES if n < len(usable)]
    print(f"building circuits from {len(usable)} of {len(scores)} edges")
    circuits = C.connected_circuits(usable, sizes)
    # Random ones come from the same edges, so the comparison is fair with --toward-su as well.
    randoms = [C.random_circuits(usable, sizes, seed) for seed in range(RANDOM_CIRCUITS)]
    # Cuts leave the input's own edges alone: cutting those just hides the input, which
    # would break any behaviour and prove nothing about the circuit.
    inner = {e: s for e, s in usable.items() if e[0] != "emb"}
    cuts = {n: [e for e in circuits[n] if e in inner] for n in sizes}
    random_cuts = [{n: C.random_edges(inner, len(cuts[n]), seed) for n in sizes} for seed in range(RANDOM_CIRCUITS)]

    pairs, t = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit), time.time()
    columns = ("only_circuit", "only_random", "circuit_cut", "random_cut")
    result = {c: {n: [] for n in sizes} for c in columns}
    gaps, skipped = [], 0
    for p in pairs:
        m_clean, m_corr, score = baseline(model, metric, p)
        if abs(m_clean - m_corr) < MIN_GAP:
            skipped += 1
            continue
        gaps.append([p.style, p.n, m_clean, m_corr])
        for n in sizes:
            result["only_circuit"][n].append(score(keep=circuits[n]))
            result["circuit_cut"][n].append(score(cut=cuts[n]))
            result["only_random"][n] += [score(keep=c[n]) for c in randoms]
            result["random_cut"][n] += [score(cut=c[n]) for c in random_cuts]
        if len(gaps) == 1:
            print(f"first pair took {time.time() - t:.0f}s, {len(pairs)} to do", flush=True)
    print(f"\n{len(gaps)} held-out pairs used, {skipped} skipped (their two prompts gave nearly the same decision)")
    print("1.00 = behaves like the clean prompt, 0.00 = like the corrupted prompt")
    print(f"{'':>13} | {'keep only these edges':^23} | {'cut these, keep the rest':^30}")
    print(f"{'size':>5} {'edges':>7} | {'circuit':>11} {'random':>11} | {'edges':>7} {'circuit':>10} {'random':>11}")
    for n in sizes:
        print(f"{n:>5} {len(circuits[n]):>7} | {mean(result['only_circuit'][n]):>11.2f} "
              f"{mean(result['only_random'][n]):>11.2f} | {len(cuts[n]):>7} "
              f"{mean(result['circuit_cut'][n]):>10.2f} {mean(result['random_cut'][n]):>11.2f}")
    print("Good circuit: 'keep' near 1 for circuit and near 0 for random; 'cut' near 0 for circuit and near 1 for random.")
    report(t, len(pairs))
    name = f"verify_{a.pair}{'_toward_su' if a.toward_su else ''}.json"
    save(folder, name, {"pair": a.pair, "skipped": skipped, "prompts": gaps, **result,
                                           "circuits": {n: [list(e) for e in c] for n, c in circuits.items()}})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stage", choices=["behaviour", "components", "find", "verify"])
    a.add_argument("--model", required=True, help="HuggingFace name, e.g. Qwen/Qwen3.5-4B")
    a.add_argument("--pair", default="refusal", choices=P.PAIRS)
    a.add_argument("--limit", type=int, help="use only N pairs, spread evenly")
    a.add_argument("--toward-su", action="store_true", help="verify: use only edges that push towards su")
    a.add_argument("--offload", action="store_true", help="split the model over GPU and RAM (behaviour only)")
    a.add_argument("--gpu-gb", type=float, default=4.0, help="GPU share of the weights with --offload")
    a = a.parse_args()
    if a.offload and a.stage != "behaviour":
        raise SystemExit("--offload only works for `behaviour`.")
    kw = {"device_map": "auto", "max_memory": {0: f"{a.gpu_gb}GB", "cpu": "12GB"}} if a.offload else {}
    model, tok = C.load(a.model, **kw)
    metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))
    folder = PROJECT_ROOT / "results" / "circuits" / a.model.split("/")[-1]
    {"behaviour": behaviour, "components": components, "find": find, "verify": verify}[a.stage](model, tok, metric, a, folder)


if __name__ == "__main__":
    main()
