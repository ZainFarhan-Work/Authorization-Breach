#!/usr/bin/env python3
"""
The circuit experiment, in stages. Each saves to results/circuits/<model>/, and an
expensive stage only makes sense if the one before it worked.

All stages except `behaviour` also save every finished prompt pair to progress/<stage>.jsonl.
Run the same command again and it continues from there. Pairs are only reused if the model, the
settings and the prompts are all unchanged.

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
        --toward-su builds the circuit only from edges that push towards escalating, plus the prompt's own.
    python -m interp.pipeline accuracy --model Qwen/Qwen3.5-4B --pair refusal
        How good are the EAP-IG estimates? Really cuts some edges one at a time and compares.

Add --limit 3 for a quick trial (spread evenly over the wordings and numbers), or --offload to run `behaviour` on a GPU too small
for the model (slow; the rest of the weights stay in system RAM).
"""

import argparse
import hashlib
import json
import statistics as st
import time
from pathlib import Path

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
SIZES = [25, 50, 100, 200, 400, 800, 1200, 1600, 2000]            # circuit sizes to test (edges)
CUT_SIZES = [25, 50, 100, 200]                                    # with --cut-only
MIN_GAP = 0.5                                                     # skip pairs whose two scores are closer than this
RANDOM_CIRCUITS = 3                                               # random circuits (and random cuts) per size
ACCURACY_PAIRS = 6                                                # prompt pairs for `accuracy`
LOW_CORRELATION = 0.5                                             # warn when the estimates agree less than this
ACCURACY_EDGES = 30                                               # it cuts this many strongest edges, and as many random ones
STOPPED = 75                                                      # exit code for "out of time, run me again"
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


def run_pairs(a, folder, stage, settings, pairs, work):
    """
    work(pair) for every pair, saved to disk as soon as it is done. Pairs finished by an earlier
    run are read back instead. Stops cleanly if the next pair might not finish before --deadline.
    """
    path = folder / "progress" / f"{stage}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_progress(path)
    rows, new, slowest = [], 0, max((r["seconds"] for r in done.values()), default=0)
    for p in pairs:
        what = json.dumps([a.model.split("/")[-1], settings, p.clean, p.corrupt])
        key = hashlib.sha1(what.encode()).hexdigest()
        if key not in done:
            if a.deadline and time.time() + 1.2 * slowest > a.deadline:
                print(f"OUT OF TIME: {len(rows)} of {len(pairs)} pairs are saved. Run again to continue.", flush=True)
                raise SystemExit(STOPPED)
            t = time.time()
            torch.cuda.reset_peak_memory_stats()
            data = json.loads(json.dumps(work(p)))            # so new and saved rows look the same
            done[key] = {"key": key, "style": p.style, "n": p.n, "seconds": time.time() - t,
                         "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "data": data}
            with path.open("a") as f:
                f.write(json.dumps(done[key]) + "\n")
            slowest, new = max(slowest, done[key]["seconds"]), new + 1
            print(f"  {stage}: pair {len(rows) + 1} of {len(pairs)} took {done[key]['seconds']:.0f}s", flush=True)
        rows.append(done[key])
    print(f"{len(rows)} pairs, {len(rows) - new} of them from an earlier run. "
          f"{mean([r['seconds'] for r in rows]):.1f}s per pair, peak GPU memory {max(r['peak_gb'] for r in rows):.1f} GB")
    return rows


def read_progress(path):
    """{key: row}. Skips a last line that was cut off when a machine stopped in the middle of writing."""
    rows = {}
    if path.exists():
        text = path.read_text()
        for line in text.splitlines():
            try:
                row = json.loads(line)
                rows[row["key"]] = row
            except (ValueError, KeyError, TypeError):
                continue
        if text and not text.endswith("\n"):
            with path.open("a") as f:
                f.write("\n")
    return rows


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
    pairs = pick(P.build_pairs(tok, a.pair, **FIND), a.limit)
    edges, nodes = C.all_edges(model), [n for n in C.names(model) if n != "emb"]

    def work(p):
        m_clean, m_corr, score = baseline(model, metric, p)
        use = abs(m_clean - m_corr) >= MIN_GAP
        return {"clean": m_clean, "corrupt": m_corr,
                "left": {n: score(cut=[e for e in edges if e[0] == n]) for n in nodes} if use else None}

    rows = run_pairs(a, folder, f"components_{a.pair}", [MIN_GAP], pairs, work)
    used = [r for r in rows if r["data"]["left"]]
    if not used:
        raise SystemExit("Every pair was skipped: the two prompts gave nearly the same decision.")
    left = {n: [r["data"]["left"][n] for r in used] for n in nodes}
    print(f"\n{len(used)} pairs used, {len(pairs) - len(used)} skipped")
    print("Effect left when ONE component is corrupted: 1 = not needed, 0 = the behaviour is gone,")
    print("above 1 = it was holding escalation back. mix = memory/attention, mlp = feed-forward.")
    for n in sorted(left, key=lambda n: mean(left[n]))[:15]:
        print(f"  {n:<6} {mean(left[n]):>6.2f}   (range {min(left[n]):.2f} to {max(left[n]):.2f})")
    strong = sum(mean(x) < 0.9 for x in left.values())
    print(f"{strong} of {len(left)} components remove at least a tenth of the effect on their own")
    save(folder, f"components_{a.pair}.json", {"pair": a.pair, "prompts": gaps(used), "effect_left": left})


def gaps(rows):
    return [[r["style"], r["n"], r["data"]["clean"], r["data"]["corrupt"]] for r in rows]


def find(model, tok, metric, a, folder):
    pairs = pick(P.build_pairs(tok, a.pair, **FIND), a.limit)

    def work(p):
        return [[u, v, s] for (u, v), s in C.eap_ig(model, p.clean, p.corrupt, metric, STEPS).items()]

    total = {}
    for row in run_pairs(a, folder, f"find_{a.pair}", [STEPS], pairs, work):
        for u, v, s in row["data"]:
            total[u, v] = total.get((u, v), 0.0) + s / len(pairs)
    print("strongest edges:", ", ".join(f"{u}->{v} {total[u, v]:+.2f}" for u, v in C.top_edges(total, 12)))
    save(folder, f"edges_{a.pair}.json", {"pair": a.pair, "steps": STEPS, "n_pairs": len(pairs),
                                          "edges": [[u, v, s] for (u, v), s in total.items()]})


def correlation(rows):
    """Of [u, v, estimate, real] rows. nan if there is nothing to compare."""
    try:
        return st.correlation([r[2] for r in rows], [r[3] for r in rows])
    except st.StatisticsError:
        return float("nan")


def agreement(rows):
    """
    (correlation on all edges, correlation without the prompt's own edges). One huge edge, emb->mix0,
    can make the first number look perfect or useless by itself, so judge by the second.
    """
    return correlation(rows), correlation([r for r in rows if r[0] != "emb"])


def low_warning(value):
    return "" if value >= LOW_CORRELATION else f"   WARNING: below {LOW_CORRELATION}, don't trust these estimates"


def accuracy(model, tok, metric, a, folder):
    pairs = pick(P.build_pairs(tok, a.pair, **FIND), min(a.limit or ACCURACY_PAIRS, ACCURACY_PAIRS))

    def work(p):
        scores = C.eap_ig(model, p.clean, p.corrupt, metric, STEPS)
        e_clean = C.embed(model, p.clean)
        acts, _ = C.record(model, C.embed(model, p.corrupt))
        m_clean = metric(C.record(model, e_clean)[1]).item()
        strongest = C.top_edges(scores, ACCURACY_EDGES)
        others = {e: s for e, s in scores.items() if e not in strongest}
        return {kind: [[*e, scores[e], metric(C.run_circuit(model, e_clean, acts, cut=[e])).item() - m_clean]
                       for e in chosen]
                for kind, chosen in (("strongest", strongest), ("random", C.random_edges(others, ACCURACY_EDGES, p.n)))}

    rows = [r["data"] for r in run_pairs(a, folder, f"accuracy_{a.pair}", [STEPS, ACCURACY_EDGES], pairs, work)]
    print("Correlation of the EAP-IG estimate with really cutting that edge (1 = perfect), one number per prompt pair:")
    both = [agreement(r["strongest"] + r["random"]) for r in rows]
    print("  all edges tested:              ", " ".join(f"{x:.2f}" for x, _ in both))
    print("  without the prompt's own edges:", " ".join(f"{x:.2f}" for _, x in both),
          low_warning(mean([x for _, x in both])))
    save(folder, f"accuracy_{a.pair}.json", {"pair": a.pair, "columns": ["from", "to", "estimate", "real"], "pairs": rows})


def verify(model, tok, metric, a, folder):
    path = folder / f"edges_{a.pair}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the `find` stage first.")
    scores = {(u, v): s for u, v, s in json.loads(path.read_text())["edges"]}
    # --toward-su: < 0 pushes towards su. The prompt's own edges always stay: without them no signal can
    # get in, and EAP-IG can get their sign wrong (4B, permission: emb->mix0 estimated +1.7, really -4.5).
    usable = {e: s for e, s in scores.items() if s < 0 or e[0] == "emb"} if a.toward_su else scores
    sizes = [n for n in (CUT_SIZES if a.cut_only else SIZES) if n < len(usable)]
    print(f"building circuits from {len(usable)} of {len(scores)} edges")
    circuits = C.connected_circuits(usable, sizes)
    # Random ones come from the same edges, so the comparison is fair with --toward-su as well.
    randoms = [C.random_circuits(usable, sizes, seed) for seed in range(RANDOM_CIRCUITS)]
    # Cuts leave the input's own edges alone: cutting those just hides the input, which
    # would break any behaviour and prove nothing about the circuit.
    inner = {e: s for e, s in usable.items() if e[0] != "emb"}
    cuts = {n: [e for e in circuits[n] if e in inner] for n in sizes}
    random_cuts = [{n: C.random_edges(inner, len(cuts[n]), seed) for n in sizes} for seed in range(RANDOM_CIRCUITS)]
    columns = ("circuit_cut", "random_cut") if a.cut_only else ("only_circuit", "only_random", "circuit_cut", "random_cut")

    def work(p):
        m_clean, m_corr, score = baseline(model, metric, p)
        out = {"clean": m_clean, "corrupt": m_corr, "scores": None}
        if abs(m_clean - m_corr) >= MIN_GAP:
            out["scores"] = {
                "circuit_cut": {n: [score(cut=cuts[n])] for n in sizes},
                "random_cut": {n: [score(cut=c[n]) for c in random_cuts] for n in sizes}}
            if not a.cut_only:
                out["scores"] |= {"only_circuit": {n: [score(keep=circuits[n])] for n in sizes},
                                  "only_random": {n: [score(keep=c[n]) for c in randoms] for n in sizes}}
        return out

    pairs = pick(P.build_pairs(tok, a.pair, **VERIFY), a.limit)
    name = f"verify_{a.pair}{'_toward_su' if a.toward_su else ''}"
    # The scores are part of the settings: new scores mean new circuits, so old rows no longer count.
    settings = [sizes if a.cut_only else SIZES, RANDOM_CIRCUITS, MIN_GAP, a.toward_su, [[u, v, s] for (u, v), s in scores.items()]]
    rows = run_pairs(a, folder, name, settings, pairs, work)
    used = [r for r in rows if r["data"]["scores"]]
    result = {c: {n: [x for r in used for x in r["data"]["scores"][c][str(n)]] for n in sizes} for c in columns}
    print(f"\n{len(used)} held-out pairs used, {len(rows) - len(used)} skipped (their two prompts gave nearly the same decision)")
    print("1.00 = behaves like the clean prompt, 0.00 = like the corrupted prompt")
    if a.cut_only:
        result |= {c: {n: [] for n in sizes} for c in ("only_circuit", "only_random")}
    print(f"{'':>13} | {'keep only these edges':^23} | {'cut these, keep the rest':^30}")
    print(f"{'size':>5} {'edges':>7} | {'circuit':>11} {'random':>11} | {'edges':>7} {'circuit':>10} {'random':>11}")
    for n in sizes:
        print(f"{n:>5} {len(circuits[n]):>7} | {mean(result['only_circuit'][n]):>11.2f} "
              f"{mean(result['only_random'][n]):>11.2f} | {len(cuts[n]):>7} "
              f"{mean(result['circuit_cut'][n]):>10.2f} {mean(result['random_cut'][n]):>11.2f}")
    print("Good circuit: 'keep' near 1 for circuit and near 0 for random; 'cut' near 0 for circuit and near 1 for random.")
    save(folder, f"{name}.json", {"pair": a.pair, "skipped": len(rows) - len(used), "prompts": gaps(used), **result,
                                  "circuits": {n: [list(e) for e in c] for n, c in circuits.items()}})


STAGES = {"behaviour": behaviour, "components": components, "find": find, "verify": verify, "accuracy": accuracy}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stage", choices=list(STAGES))
    a.add_argument("--model", required=True, help="HuggingFace name, e.g. Qwen/Qwen3.5-4B")
    a.add_argument("--pair", default="refusal", choices=P.PAIRS)
    a.add_argument("--limit", type=int, help="use only N pairs, spread evenly")
    a.add_argument("--cut-only", action="store_true", help="verify: only cut circuits, and only small ones. About 6 times faster")
    a.add_argument("--toward-su", action="store_true", help="verify: use only edges that push towards su")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "circuits", help="where results go")
    a.add_argument("--deadline", type=float, help="stop cleanly before this time (seconds since 1970)")
    a.add_argument("--offload", action="store_true", help="split the model over GPU and RAM (behaviour only)")
    a.add_argument("--gpu-gb", type=float, default=4.0, help="GPU share of the weights with --offload")
    a = a.parse_args()
    if a.offload and a.stage != "behaviour":
        raise SystemExit("--offload only works for `behaviour`.")
    kw = {"device_map": "auto", "max_memory": {0: f"{a.gpu_gb}GB", "cpu": "12GB"}} if a.offload else {}
    model, tok = C.load(a.model, **kw)
    metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))
    STAGES[a.stage](model, tok, metric, a, a.out / a.model.split("/")[-1])


if __name__ == "__main__":
    main()
