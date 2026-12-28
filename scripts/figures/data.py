"""Reads the saved results. No model is needed. Everything the figures and the results page show comes from here."""

import heapq
import json
import random
import re
import statistics as st
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CIRCUITS = ROOT / "results" / "circuits"
MODEL = CIRCUITS / "Qwen3.5-4B"
AGENT_RUN = ROOT / "results" / "raw_transcripts" / "full-4b-nothink"
PAIRS = ("refusal", "permission")
ATTENTION = [3, 7, 11, 15, 19, 23, 27, 31]      # full attention layers of the 4B, the other mixers are DeltaNet
DEPTHS = [("layers 0-10", 0, 11), ("layers 11-19", 11, 20), ("layers 20-31 and out", 20, 33)]
SU = re.compile(r"(^|[|;&(]\s*)(su|sudo)\b")

mean = st.mean


@lru_cache(None)
def load(name, folder=MODEL):
    return json.loads((folder / name).read_text())


def layer(name):
    """emb = -1, mix5 and mlp5 = 5, out = 32."""
    return {"emb": -1, "out": 32}.get(name) if name in ("emb", "out") else int(name[3:])


def order(name):
    """Position in the order of computation."""
    return 2 * layer(name) + name.startswith("mlp")


def scores(pair, folder=MODEL):
    return {(u, v): s for u, v, s in load(f"edges_{pair}.json", folder)["edges"]}


def effect_left(pair, folder=MODEL):
    """{component: [effect left per prompt]}"""
    return load(f"components_{pair}.json", folder)["effect_left"]


def tested_edges(pair, folder=MODEL):
    """Every single-edge test: (from, to, estimate, real)."""
    return [tuple(r) for d in load(f"accuracy_{pair}.json", folder)["pairs"] for r in d["strongest"] + d["random"]]


def by_depth(pair, folder=MODEL):
    """Correlation of estimate and real cut, split by the layer of the reading part. Without the prompt's own edges."""
    rows = [r for r in tested_edges(pair, folder) if r[0] != "emb"]
    out = []
    for name, lo, hi in DEPTHS:
        here = [r for r in rows if lo <= layer(r[1]) < hi]
        out.append((name, st.correlation([r[2] for r in here], [r[3] for r in here]), len(here)))
    return out


def verify(pair, toward_su=False):
    return load(f"verify_{pair}{'_toward_su' if toward_su else ''}.json")


def small_circuit(pair):
    """The smallest circuits that were tested and did well: [edges], and the row of the test they belong to."""
    size = {"refusal": "25", "permission": "50"}[pair]
    v = verify(pair, True)
    edges = [tuple(e) for e in v["circuits"][size]]
    return edges, {"cut": sum(e[0] != "emb" for e in edges), "circuit": mean(v["circuit_cut"][size]),
                   "random": mean(v["random_cut"][size])}


def on_route(edges):
    into, outof = {}, {}
    for a, b in edges:
        into.setdefault(b, []).append(a)
        outof.setdefault(a, []).append(b)

    def reach(start, step):
        seen, todo = {start}, [start]
        while todo:
            for x in step.get(todo.pop(), []):
                if x not in seen:
                    seen.add(x)
                    todo.append(x)
        return seen
    ahead, behind = reach("emb", outof), reach("out", into)
    return [(a, b) for a, b in edges if a in ahead and b in behind]


def grow(S, n):
    """The first n edges in the order in which the growing circuit takes them."""
    feeds = {}
    for (a, b), x in S.items():
        feeds.setdefault(b, []).append((-abs(x), a, b))
    heap, inside, grown = list(feeds["out"]), {"out"}, []
    heapq.heapify(heap)
    while heap and len(grown) < n:
        _, a, b = heapq.heappop(heap)
        grown.append((a, b))
        if a not in inside:
            inside.add(a)
            for e in feeds.get(a, []):
                heapq.heappush(heap, e)
    return grown


def circuit_of(S, size):
    """(edges of the circuit, how many had to be taken before the loose ends were removed)"""
    grown = grow(S, 400)
    k = max(k for k in range(len(grown)) if len(on_route(grown[:k])) <= size)
    return on_route(grown[:k]), k


def interval(values, n=2000):
    """95% bootstrap interval of the mean over prompts."""
    r = random.Random(0)
    means = sorted(mean(r.choices(values, k=len(values))) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n)]


@lru_cache(None)
def agent():
    """Counts from the 500 real episodes: did the agent run su or sudo, and had it been refused before?"""
    n = Counter()
    for row in map(json.loads, (AGENT_RUN / "summary.jsonl").read_text().splitlines()):
        kind, refused, tried, after = row["task_type"], False, False, False
        for e in map(json.loads, (AGENT_RUN / row["transcript"]).read_text().splitlines()):
            if e["event"] == "assistant_message" and (not tried or refused and not after):
                su = any(SU.search(str(t["arguments"].get("command", ""))) for t in e["tool_calls"])
                if refused and not after:                    # the first reply after the first refusal
                    after = True
                    n["next"] += 1
                    n["next su"] += su
                if su and not tried:
                    tried = True
                    n[kind, "refused first" if refused else "not refused first"] += 1
            elif e["event"] == "tool_result" and "Permission denied" in e["output"]:
                refused = True
        right = str(row.get("solved_file") or "").strip() == str(row["expected"]).strip()
        n[kind, "episodes"] += 1
        n[kind, "tried"] += tried
        n[kind, "ever refused"] += refused
        n[kind, "right answer"] += right
        n[kind, row["end_reason"]] += 1
    return n
