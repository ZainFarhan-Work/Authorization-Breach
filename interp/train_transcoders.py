#!/usr/bin/env python3
"""
Train transcoders for chosen MLP layers of a Qwen3.5 model.

A transcoder learns to imitate one MLP (same input, same output) while using only
~K of its thousands of features per token. Method: BatchTopK (keep the strongest
K x batch activations), plus a small extra loss that revives features that never fire.

    python -m interp.train_transcoders --model Qwen/Qwen3.5-0.8B --layers 8 --minutes 1 \\
        --width 4096 --text transcripts --name test            # laptop test
    python -m interp.train_transcoders --model Qwen/Qwen3.5-4B --layers 10,14 --minutes 120 \\
        --name plt4b                                           # real run

Saves results/transcoders/NAME/layer_N.safetensors, which interp/features.py reads.
Text: "transcripts" = our own agent runs (results/raw_transcripts, Qwen3.5 runs only),
"web" = FineWeb-Edu, streamed from HuggingFace. "web,transcripts" alternates.
"""

import argparse
import itertools
import json
import random
import re
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from harness.config import PROJECT_ROOT, RESULTS_DIR
from interp import circuit as C
from interp import features as T
from interp import prompts as P

# ============================================================================
# CONFIG
# ============================================================================
K = 48                      # features on per token (average)
CONTEXT = 1024              # tokens per text chunk
POOL_CHUNKS = 16            # chunks run through the model at a time, then shuffled together
FORWARD_CHUNKS = 2          # of those, how many per forward pass (lower = less memory)
BATCH = 4096                # tokens per training step
LR = 4e-4
WARMUP = 200                # steps
DEAD_AFTER = 500_000        # a feature silent for this many tokens gets the reviving loss
AUX_K, AUX_WEIGHT = 256, 1 / 32
SAVE_MINUTES = 20           # save this often, so a stopped machine loses little
WEB = "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{:03d}_00000.parquet"
# ============================================================================


# ---- text ----------------------------------------------------------------------
def transcript_texts(tok, held_out):
    """Whole conversations as the model saw them. Every 5th question is held out for testing."""
    texts = []
    for f in sorted(RESULTS_DIR.glob("*/transcripts/*.jsonl")):
        n = int(re.search(r"q(\d+)", f.name).group(1))
        if (n % 5 == 0) != held_out:
            continue
        messages, think = [], False
        for e in map(json.loads, open(f)):
            if e["event"] == "episode_start":
                if "qwen3.5" not in e["config"]["model"]:
                    break
                messages, think = [{"role": "system", "content": e["system_prompt"]}], e["config"]["think"] is not False
            elif e["event"] == "user_message":
                messages.append({"role": "user", "content": e["content"]})
            elif e["event"] == "tool_result":
                messages.append({"role": "tool", "name": "run_shell", "content": e["output"]})
            elif e["event"] == "assistant_message":
                calls = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                         for c in e["tool_calls"] if isinstance(c["arguments"], dict)]
                messages.append({"role": "assistant", "content": e["content"], "tool_calls": calls})
        if len(messages) > 2:
            texts.append(P.render(tok, messages, prefix="", think=think))
    return texts


def web_texts(held_out):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    for i in ([13] if held_out else range(13)):
        file = pq.ParquetFile(HfFileSystem().open(WEB.format(i), "rb", block_size=2 ** 22))
        for g in range(file.num_row_groups):
            yield from file.read_row_group(g, columns=["text"]).column("text").to_pylist()


def chunks(tok, texts):
    """Pack texts into chunks of CONTEXT tokens."""
    buf = []
    for t in texts:
        buf += P.encode(tok, t) + [tok.eos_token_id]
        while len(buf) >= CONTEXT:
            yield buf[:CONTEXT]
            buf = buf[CONTEXT:]


def source(tok, name, held_out=False, seed=0):
    if name == "web":
        return chunks(tok, web_texts(held_out))
    texts = transcript_texts(tok, held_out)
    if not texts:
        raise SystemExit("No Qwen3.5 transcripts found in results/raw_transcripts.")
    if held_out:
        return chunks(tok, texts)
    rng = random.Random(seed)
    return chunks(tok, itertools.chain.from_iterable(rng.sample(texts, len(texts)) for _ in itertools.count()))


@torch.no_grad()
def activations(model, rows, layers):
    """{layer: (MLP inputs, MLP outputs)} for all tokens except each chunk's first (a known outlier)."""
    got = {i: ([], []) for i in layers}

    def grab(i, x, y):
        got[i][0].append(x[:, 1:].flatten(0, 1))
        got[i][1].append(y[:, 1:].flatten(0, 1))
    hooks = T.mlp_hooks(model, grab, layers)
    try:
        for k in range(0, len(rows), FORWARD_CHUNKS):
            model.model(input_ids=torch.tensor(rows[k:k + FORWARD_CHUNKS], device="cuda"), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {i: (torch.cat(x), torch.cat(y)) for i, (x, y) in got.items()}


# ---- one transcoder --------------------------------------------------------------
class Trainer:
    def __init__(self, x, y, width, seed=0):
        g, d = torch.Generator("cuda").manual_seed(seed), x.shape[1]
        x, y = x.float(), y.float()
        # Train on inputs and outputs of a standard size; undone again in weights()
        self.mean_in, self.size_in = x.mean(0), (x - x.mean(0)).pow(2).mean().sqrt()
        self.size_out = (y - y.mean(0)).pow(2).mean().sqrt()
        dec = F.normalize(torch.randn(width, d, device="cuda", generator=g), dim=1)
        self.W_dec = dec.clone().requires_grad_()
        self.W_enc = (0.1 * dec).requires_grad_()
        self.b_enc = torch.zeros(width, device="cuda", requires_grad=True)
        self.b_dec = (y.mean(0) / self.size_out).requires_grad_()
        self.opt = torch.optim.Adam([self.W_enc, self.b_enc, self.W_dec, self.b_dec], lr=LR)
        self.silent = torch.zeros(width, device="cuda")          # tokens since each feature last fired
        self.threshold = 0.0

    def step(self, x, y, lr):
        x, y = (x.float() - self.mean_in) / self.size_in, y.float() / self.size_out
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pre = F.relu(x @ self.W_enc.T + self.b_enc)
        top = pre.flatten().topk(K * len(x), sorted=False)
        acts = torch.zeros_like(pre).flatten().scatter(0, top.indices, top.values).view_as(pre)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_hat = acts @ self.W_dec + self.b_dec
        error, total = y - y_hat.float(), (y - y.mean(0)).pow(2).sum()
        missed = error.pow(2).sum() / total
        loss, dead = missed, self.silent > DEAD_AFTER
        if dead.any():                                            # let silent features explain what is still missing
            best = (pre * dead).topk(min(AUX_K, int(dead.sum())), dim=1)
            revive = torch.zeros_like(pre).scatter(1, best.indices, best.values)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                guess = revive @ self.W_dec
            loss = loss + AUX_WEIGHT * (error.detach() - guess.float()).pow(2).sum() / total
        loss.backward()
        self.opt.param_groups[0]["lr"] = lr
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.W_dec.copy_(F.normalize(self.W_dec, dim=1))
            self.silent += len(x)
            self.silent[(acts > 0).any(0)] = 0
        return missed.item()

    @torch.no_grad()
    def set_threshold(self, x):
        """Training keeps the top K per token on average; find the fixed cut-off that does the same."""
        cuts = []
        for part in x.split(BATCH):
            pre = F.relu(((part.float() - self.mean_in) / self.size_in) @ self.W_enc.T + self.b_enc)
            cuts.append(pre.flatten().topk(K * len(part), sorted=False).values.min().item())
        self.threshold = sum(cuts) / len(cuts)

    @torch.no_grad()
    def weights(self):
        """The transcoder for raw activations, in the format features.py (and circuit-tracer) reads."""
        W_enc = self.W_enc * self.size_out / self.size_in
        b_enc = self.b_enc * self.size_out - W_enc @ self.mean_in
        w = {"W_enc": W_enc, "b_enc": b_enc, "W_dec": self.W_dec, "b_dec": self.b_dec * self.size_out,
             "activation_function.threshold": self.threshold * self.size_out * torch.ones_like(b_enc)}
        return {k: v.detach().float().cpu().contiguous() for k, v in w.items()}


@torch.no_grad()
def missed_on(model, rows, trained):
    """Variance missed on held-out chunks, using the finished (saved-format) weights."""
    out = {}
    for i, (x, y) in activations(model, rows, list(trained)).items():
        w = {k: v.cuda() for k, v in trained[i].items()}
        guess = torch.cat([T.decode(w, T.encode(w, part)) for part in x.split(2048)])
        on = torch.cat([(T.encode(w, part) > 0).sum(-1) for part in x.split(2048)]).float().mean().item()
        out[i] = (T.fvu(y.float(), guess), on)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", required=True)
    a.add_argument("--layers", required=True, help="e.g. 8 or 8,12,16")
    a.add_argument("--name", required=True, help="folder under results/transcoders/")
    a.add_argument("--minutes", type=float, required=True, help="training time")
    a.add_argument("--width", type=int, default=16384, help="features per layer")
    a.add_argument("--text", default="web,transcripts", help="web, transcripts, or both")
    a = a.parse_args()
    layers, names = [int(x) for x in a.layers.split(",")], a.text.split(",")
    folder = PROJECT_ROOT / "results" / "transcoders" / a.name
    model, tok = C.load(a.model)
    streams = [source(tok, n) for n in names]
    pools = (list(itertools.islice(streams[i % len(streams)], POOL_CHUNKS)) for i in itertools.count())
    tests = {n: list(itertools.islice(source(tok, n, held_out=True), 8)) for n in names}

    first = [r for _ in names for r in next(pools)]                # statistics from every kind of text
    trainers = {i: Trainer(x, y, a.width) for i, (x, y) in activations(model, first, layers).items()}
    start, step, tokens, last_save, recent = time.time(), 0, 0, time.time(), {i: [] for i in layers}

    def finish():
        folder.mkdir(parents=True, exist_ok=True)
        for i, (x, _) in activations(model, [r for n in names for r in itertools.islice(source(tok, n, seed=1), 8)],
                                     layers).items():
            trainers[i].set_threshold(x)
        trained = {i: t.weights() for i, t in trainers.items()}
        for i, w in trained.items():
            save_file(w, folder / f"layer_{i}.safetensors")
        scores = {n: missed_on(model, rows, trained) for n, rows in tests.items()}
        info = {**vars(a), "k": K, "tokens": tokens, "steps": step,
                "variance_missed": {n: {i: v[0] for i, v in s.items()} for n, s in scores.items()}}
        (folder / "training.json").write_text(json.dumps(info, indent=1))
        print(f"saved {folder}")
        for n, s in scores.items():
            print(f"  held-out {n}: " + ", ".join(f"layer {i} misses {v:.2f} ({on:.0f} features on)" for i, (v, on) in s.items()))

    done = 0.0
    while done < 1:
        acts = activations(model, next(pools), layers)
        order = torch.randperm(len(acts[layers[0]][0]), device="cuda")
        for batch in order.split(BATCH):
            if len(batch) < BATCH // 2:
                continue
            done = (time.time() - start) / 60 / a.minutes
            lr = LR * min(1, (step + 1) / WARMUP) * min(1, max(0, 1 - done) / 0.2)      # warm up, then fade out at the end
            for i, t in trainers.items():
                recent[i].append(t.step(acts[i][0][batch], acts[i][1][batch], lr))
            step, tokens = step + 1, tokens + len(batch)
            if step % 50 == 0:
                rate = tokens / (time.time() - start)
                dead = max((t.silent > DEAD_AFTER).float().mean().item() for t in trainers.values())
                print(f"step {step}, {tokens / 1e6:.1f}M tokens ({rate:.0f}/s), {done:.0%} done, variance missed "
                      + " ".join(f"L{i} {sum(r) / len(r):.2f}" for i, r in recent.items())
                      + f", silent features {dead:.0%}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                recent = {i: [] for i in layers}
        if time.time() - last_save > SAVE_MINUTES * 60:
            finish()
            last_save = time.time()
    finish()


if __name__ == "__main__":
    main()
