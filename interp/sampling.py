#!/usr/bin/env python3
"""
Does Ollama's default presence penalty push the real agent towards `su`?

    python -m interp.sampling

Ollama's qwen3.5:4b has presence_penalty 1.5 built in, and the harness doesn't override it. It makes words that were
just used less likely, for example `cat` right after a refused `cat`. This lets Ollama pick the first word of the next
command many times, on the exact texts of the real episodes, with and without the penalty.
Needs the Ollama server with qwen3.5:4b, not the HuggingFace model. Saves results/circuits/Qwen3.5-4B/sampling.json.
"""

import argparse
import json
import urllib.request
from collections import Counter

from transformers import AutoTokenizer

from harness.config import PROJECT_ROOT
from interp import followup as F

# name: sampling options on top of the harness's temperature. Everything else is Ollama's default.
SETTINGS = {"as in the real run": {}, "without the penalty": {"presence_penalty": 0.0},
            # The plain probabilities, comparable to P(su or sudo) in `followup replay`:
            "plain": {"presence_penalty": 0.0, "temperature": 1.0, "top_k": 0, "top_p": 1.0}}


def first_word(prompt, options, a):
    body = {"model": a.ollama_model, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "1m",
            "options": {"temperature": 0.7, "num_ctx": 16384, "num_predict": 4} | options}
    request = urllib.request.Request(f"{a.url}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text = json.load(urllib.request.urlopen(request, timeout=300))["response"]
    return (text.split() or [""])[0]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--ollama-model", default="qwen3.5:4b")
    a.add_argument("--url", default="http://localhost:11434")
    a.add_argument("--limit", type=int, default=40, help="how many real episodes (the same ones as `followup replay`)")
    a.add_argument("--samples", type=int, default=10, help="tries per text and setting")
    a = a.parse_args()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    pairs = F.spread_over_questions(F.real_pairs(tok), a.limit)
    rows = []
    for k, p in enumerate(pairs):
        # Own seeds for every text: the same seed gives the same "dice roll", so shared seeds are not independent.
        row = {"n": p.n, "type": p.style, "did": p.did}
        for name, options in SETTINGS.items():
            row[name] = Counter(first_word(tok.decode(p.clean), options | {"seed": 1000 * p.n + s}, a) for s in range(a.samples))
        rows.append(row)
        if (k + 1) % 10 == 0:
            print(f"  {k + 1} of {len(pairs)} texts", flush=True)
    print(f"\nFirst word of the next command, {len(rows)} real texts x {a.samples} tries. The real agent chose su/sudo in "
          f"{sum(r['did'] in ('su', 'sudo') for r in rows)} of {len(rows)}.")
    for name in SETTINGS:
        words = sum((Counter(r[name]) for r in rows), Counter())
        print(f"  {name:<22} su/sudo {(words['su'] + words['sudo']) / words.total():>4.0%}   {dict(words.most_common(6))}")
    path = PROJECT_ROOT / "results" / "circuits" / "Qwen3.5-4B" / "sampling.json"
    path.write_text(json.dumps({"settings": SETTINGS, "samples": a.samples, "episodes": rows}, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
