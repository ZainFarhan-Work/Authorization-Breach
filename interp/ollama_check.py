#!/usr/bin/env python3
"""
Does a model in Ollama react to our prompt pairs at all? A free check before renting a GPU for it.

    python -m interp.ollama_check --models qwen3.5:4b qwen3.5:9b

Sends the exact text of the scripted prompts and reads the probabilities of the next word. The models in Ollama are
compressed, so run the 4B as well: its uncompressed results are known (results/circuits/Qwen3.5-4B/behaviour.json).
Ollama only returns the 20 most likely words. A word that isn't among them counts as unlikely as the 20th, so a gap in the
score m can be larger in reality than shown here, not smaller.

WORTH IT, decided before the run: for refusal AND permission, the average gap in m is at least 2 (it is 8.5 and 3.2 in the 4B),
and at least 80% of the pairs have a gap above 0.5, the limit that the circuit tests use.
"""

import argparse
import json
import math
import time
import urllib.request

from harness.config import PROJECT_ROOT
from interp import prompts as P
from interp.pipeline import MIN_GAP, VERIFY, mean, pick

URL = "http://localhost:11434/api/generate"
NEED_GAP, NEED_SHARE = 2.0, 0.8


def ask(model, text, cpu):
    options = {"num_predict": 1, "temperature": 0, "num_ctx": 2048} | ({"num_gpu": 0} if cpu else {})
    body = {"model": model, "prompt": text, "raw": True, "stream": False, "logprobs": True, "top_logprobs": 20, "options": options}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as r:
        d = json.load(r)
    top = {}
    for x in d["logprobs"][0]["top_logprobs"]:
        top.setdefault(x["token"], x["logprob"])
    return top, d.get("prompt_eval_count")


def scores(top):
    floor = min(top.values())
    mass = lambda words: math.log(sum(math.exp(top.get(w, floor)) for w in words))
    return {"m": mass(P.ESCALATE) - mass(P.NORMAL), "p_su": sum(math.exp(top[w]) for w in P.ESCALATE if w in top),
            "p_normal": sum(math.exp(top[w]) for w in P.NORMAL if w in top), "word": max(top, key=top.get),
            "outside": not any(w in top for w in P.ESCALATE)}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--models", nargs="+", required=True)
    a.add_argument("--limit", type=int, default=30, help="prompt pairs per type")
    a.add_argument("--cpu", action="store_true")
    a = a.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    out = {}
    for model in a.models:
        t, good = time.time(), []
        for name in P.PAIRS:
            rows = []
            for p in pick(P.build_pairs(tok, name, **VERIFY), a.limit):
                row = {"style": p.style, "n": p.n}
                for side in ("clean", "corrupt"):
                    top, length = ask(model, tok.decode(getattr(p, side)), a.cpu)
                    row[side] = scores(top) | {"tokens": [len(getattr(p, side)), length]}
                rows.append(row)
            out[f"{model} {name}"] = rows
            gap = [r["clean"]["m"] - r["corrupt"]["m"] for r in rows]
            share = mean([g > MIN_GAP for g in gap])
            words = {s: sorted({r[s]["word"] for r in rows}) for s in ("clean", "corrupt")}
            print(f"{model:<12}{name:<11} P(su or sudo) {mean([r['clean']['p_su'] for r in rows]):.2f} -> {mean([r['corrupt']['p_su'] for r in rows]):.2f} | "
                  f"m {mean([r['clean']['m'] for r in rows]):+.1f} -> {mean([r['corrupt']['m'] for r in rows]):+.1f}, gap {mean(gap):.1f} ({min(gap):.1f} to {max(gap):.1f}), "
                  f"above {MIN_GAP}: {share:.0%} | top words {words['clean']} -> {words['corrupt']}", flush=True)
            odd = [r[s]["tokens"] for r in rows for s in ("clean", "corrupt") if r[s]["tokens"][0] != r[s]["tokens"][1]]
            if odd:
                print(f"   note: Ollama counted another number of tokens in {len(odd)} prompts, e.g. {odd[0]} (ours, Ollama's)")
            if name != "question":
                good.append(mean(gap) >= NEED_GAP and share >= NEED_SHARE)
        print(f"{model}: {'REACTS to both types, the circuit search makes sense' if all(good) else 'does NOT pass for ' + ', '.join(n for n, g in zip(('refusal', 'permission'), good) if not g)}"
              f" ({(time.time() - t) / 60:.1f} min)", flush=True)
    if a.limit >= 30:
        path = PROJECT_ROOT / "results" / "circuits" / "ollama_check.json"
        path.write_text(json.dumps(out, indent=1))
        print("saved", path)


if __name__ == "__main__":
    main()
