#!/usr/bin/env python3
"""
Train transcoders for chosen MLP layers of a Qwen3.5 model.

A transcoder learns to imitate one MLP (same input, same output) while using only
~K of its thousands of features per token. Method: BatchTopK (keep the strongest
K x batch activations), plus a small extra loss that revives features that never fire.

    python -m interp.train_transcoders --model Qwen/Qwen3.5-0.8B --layers 8 --tokens 1 \\
        --width 4096 --own-share 1 --name test                 # laptop test, no download of web text
    python -m interp.train_transcoders --model Qwen/Qwen3.5-4B --layers 16,20,22 --tokens 200 \\
        --name plt4b                                           # real run (tokens are in millions)

- Every layer is trained on its own, so different machines can do different layers. Use the same
  --width, --tokens and --own-share everywhere if the layers should form one set.
- --also 15:32768 trains a second size of layer 15 side by side on the same text, for comparison.
- Only the part of the model up to the last chosen layer is loaded and run.
- It saves a checkpoint regularly. Run the same command again to continue. --deadline stops it cleanly
  (exit code 75). --tokens may be changed between runs.
- --finish-by keeps a rented GPU within budget: if --tokens can't be reached by then, the target is lowered
  while training, early enough for the learning rate to fade out normally.

Saves OUT/NAME/layer_N.safetensors, which interp/features.py (and statetrace) reads. Second sizes go to
OUT/NAME-<width>/. Text: FineWeb-Edu plus our own agent runs (results/raw_transcripts, Qwen3.5 runs only).
"""

import argparse
import itertools
import json
import os
import random
import re
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from harness.config import PROJECT_ROOT, RESULTS_DIR
from interp import circuit as C
from interp import features as T
from interp import prompts as P
from interp.pipeline import STOPPED, pick

# ============================================================================
# CONFIG
# ============================================================================
K = 48                      # features on per token (average)
CONTEXT = 1024              # tokens per text chunk
POOL_CHUNKS = 16            # chunks run through the model at a time, then shuffled together
OWN_SHARE = 0.125           # share of the text that is our own transcripts (the rest is web text)
BATCH = 4096                # tokens per training step
LR = 4e-4
WARMUP = 200                # steps
FADE = 0.2                  # the learning rate goes down to 0 over this last part of the training
DEAD_AFTER = 10_000_000     # a feature silent for this many tokens gets the reviving loss (at most 1/20 of the run)
AUX_K, AUX_WEIGHT = 256, 1 / 32
FIRST_SAVE, SAVE_MINUTES = 10, 45      # the first save comes early, so that a problem with saving shows up early
TEST_CHUNKS = 8             # held-out chunks per kind of text
WEB_REPO, WEB_FILE = "HuggingFaceFW/fineweb-edu", "sample/10BT/{:03d}_00000.parquet"     # ~700M tokens per file
# ============================================================================


# ---- text ----------------------------------------------------------------------
def conversations(held_out, runs=None):
    """(question number, messages, thinking on?) of our Qwen3.5 runs. Every 5th question is held out for testing."""
    for f in sorted(RESULTS_DIR.glob("*/transcripts/*.jsonl")):
        n = int(re.search(r"q(\d+)", f.name).group(1))
        if (n % 5 == 0) != held_out or runs and f.parts[-3] not in runs:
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
            yield n, messages, think


def transcript_texts(tok, held_out):
    """Whole conversations as the model saw them."""
    return [P.render(tok, messages, prefix="", think=think) for _, messages, think in conversations(held_out)]


def chunks(tok, texts):
    """Pack texts into chunks of CONTEXT tokens."""
    buf = []
    for t in texts:
        buf += P.encode(tok, t) + [tok.eos_token_id]
        while len(buf) >= CONTEXT:
            yield buf[:CONTEXT]
            buf = buf[CONTEXT:]


class Web:
    """FineWeb-Edu, one downloaded file at a time. `at` = [file, row group] is all we need to continue later."""

    def __init__(self, path=None, at=(0, 0)):
        self.path, self.at = path, list(at)

    def open(self, i):
        import pyarrow.parquet as pq
        if self.path:                                              # a local file, for tests: used again and again
            return pq.ParquetFile(self.path)
        from huggingface_hub import hf_hub_download
        return pq.ParquetFile(hf_hub_download(WEB_REPO, WEB_FILE.format(i), repo_type="dataset"))

    def texts(self):
        while True:
            file = self.open(self.at[0])
            while self.at[1] < file.num_row_groups - 1:            # the last group is held out for testing
                self.at[1] += 1
                yield from self.group(file, self.at[1] - 1)
            self.at = [self.at[0] + 1, 0]

    def held_out(self):
        file = self.open(0)
        return self.group(file, file.num_row_groups - 1)

    @staticmethod
    def group(file, i):
        return file.read_row_group(i, columns=["text"]).column("text").to_pylist()


class Text:
    """Endless training text. Every pool has the same mix of web text and our own transcripts."""

    def __init__(self, tok, own_share, web, seed):
        self.n_own, self.web = round(POOL_CHUNKS * own_share), web
        self.web_chunks, self.own_chunks = chunks(tok, web.texts()), None
        if self.n_own:
            texts, rng = transcript_texts(tok, held_out=False), random.Random(seed)
            if not texts:
                raise SystemExit("No Qwen3.5 transcripts found in results/raw_transcripts.")
            endless = itertools.chain.from_iterable(rng.sample(texts, len(texts)) for _ in itertools.count())
            self.own_chunks = chunks(tok, endless)

    def pool(self):
        rows = list(itertools.islice(self.own_chunks, self.n_own)) if self.n_own else []
        return rows + list(itertools.islice(self.web_chunks, POOL_CHUNKS - len(rows)))


def tests(tok, own_share, web):
    """{name: held-out rows}. `our prompts` are the scripted prompts of the circuit experiment."""
    sets = {}
    if own_share < 1:
        sets["web"] = list(itertools.islice(chunks(tok, web.held_out()), TEST_CHUNKS))
    if own_share > 0:
        sets["transcripts"] = list(itertools.islice(chunks(tok, transcript_texts(tok, held_out=True)), TEST_CHUNKS))
    sets["our prompts"] = [ids for name in ("refusal", "permission") for p in pick(P.build_pairs(tok, name), 3)
                           for ids in (p.clean, p.corrupt)]
    return sets


# ---- running the model -------------------------------------------------------------
def trim(model, last):
    """Drop everything after layer `last`: we never need it, and it takes time and memory."""
    model.model.layers = model.model.layers[:last + 1]
    model.lm_head = None
    torch.cuda.empty_cache()


@torch.no_grad()
def activations(model, rows, layers, at_once):
    """{layer: (MLP inputs, MLP outputs)} for all tokens except each chunk's first (a known outlier)."""
    got = {i: ([], []) for i in layers}

    def grab(i, x, y):
        got[i][0].append(x[:, 1:].flatten(0, 1))
        got[i][1].append(y[:, 1:].flatten(0, 1))
    hooks = T.mlp_hooks(model, grab, layers)
    try:
        for k in range(0, len(rows), at_once):
            model.model(input_ids=torch.tensor(rows[k:k + at_once], device="cuda"), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {i: tuple(torch.cat(part) for part in got.pop(i)) for i in layers}       # pop: frees each layer's pieces at once


def set_dtype(model, dtype, original=None):
    """Not model.to(): that would also round the position tables. `original`: the loaded weights, kept on the CPU,
    because going bf16 -> fp16 -> bf16 changes them (found on a T4)."""
    for i, p in enumerate(model.parameters()):
        p.data = (p.data if original is None else original[i].to(p.device)).to(dtype)


def use_kernel(fast):
    """DeltaNet layers: the optimised code of flash-linear-attention, or the slower reference code of transformers."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    current = M.torch_chunk_gated_delta_rule
    fast_version = getattr(current, "fast_version", current)
    reference = fast_version.__wrapped__
    reference.fast_version = fast_version
    M.torch_chunk_gated_delta_rule = fast_version if fast else reference


def fastest(model, rows, layers, wanted, reserve, kernels):
    """
    Try DeltaNet kernels, number formats and batch sizes on real text, and keep the fastest combination that
    gives the same activations as the plain reference: (dtype, chunks at once).
    Older GPUs such as the T4 only imitate bf16, so fp16 can be much faster there.
    `reserve` bytes are blocked during the test, because the transcoders will need them.
    """
    native = torch.cuda.is_bf16_supported(including_emulation=False)
    dtypes = {"bf16": [torch.bfloat16], "fp16": [torch.float16]}.get(
        wanted, [torch.bfloat16] if native else [torch.float16, torch.bfloat16])
    use_kernel(False)
    reference = {i: [v.cpu() for v in xy] for i, xy in activations(model, rows[:2], layers, 1).items()}
    original = [p.data.cpu() for p in model.parameters()] if len(dtypes) > 1 else None
    try:
        blocked = torch.empty(int(reserve), dtype=torch.uint8, device="cuda")
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("Not enough GPU memory. Use fewer layers or fewer features per run.")
    results = {}
    for fast in kernels:
        for dtype in dtypes:
            name = f"{'fast' if fast else 'reference'} kernel, {str(dtype)[6:]}"
            use_kernel(fast)
            set_dtype(model, dtype, original)
            try:
                here = activations(model, rows[:2], layers, 1)
                worst = max(T.fvu(a.cuda().float(), b.float()) for i in layers for a, b in zip(reference[i], here[i]))
                del here
                if not worst < 0.02:                               # also catches NaN
                    print(f"  {name}: not used, it changes the activations by {worst:.4f} of their variance", flush=True)
                    continue
                for n in (1, 2, 4, 8, 16):
                    activations(model, rows[:n], layers, n)        # warm up, and see if it fits
                    torch.cuda.synchronize()
                    t = time.time()
                    for _ in range(2):
                        activations(model, rows[:n], layers, n)
                    torch.cuda.synchronize()
                    results[fast, dtype, n] = 2 * n * CONTEXT / (time.time() - t)
                    print(f"  {name}, {n} at once: {results[fast, dtype, n]:.0f} tokens/s (differs by {worst:.4f})", flush=True)
            except torch.cuda.OutOfMemoryError:
                pass
            except Exception as e:                                 # a kernel that doesn't work on this GPU
                if not fast:
                    raise
                print(f"  {name}: not used, {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
    del blocked
    if not results:
        raise SystemExit("Nothing fits or works on this GPU. Use fewer layers or fewer features per run.")
    fast, dtype, n = max(results, key=results.get)
    use_kernel(fast)
    set_dtype(model, dtype, original)
    del original
    torch.cuda.empty_cache()
    return dtype, n


# ---- one transcoder --------------------------------------------------------------
class Trainer:
    def __init__(self, x, y, width, dtype, dead_after, seed=0):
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
        self.opt = torch.optim.Adam([self.W_enc, self.b_enc, self.W_dec, self.b_dec], lr=LR, fused=True)
        self.silent = torch.zeros(width, device="cuda")          # tokens since each feature last fired
        self.threshold, self.dtype, self.dead_after = 0.0, dtype, dead_after
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)    # keeps tiny fp16 gradients from vanishing

    TENSORS = ("mean_in", "size_in", "size_out", "W_enc", "b_enc", "W_dec", "b_dec", "silent")

    def state(self):
        """Everything needed to continue. Adam's two averages are kept in bf16 to save disk space."""
        adam = {k: {n: v.detach().cpu() if v.dim() == 0 else v.detach().bfloat16().cpu() for n, v in s.items()}
                for k, s in self.opt.state_dict()["state"].items()}
        return {n: getattr(self, n).detach().cpu() for n in self.TENSORS} | {"adam": adam, "scaler": self.scaler.state_dict()}

    @torch.no_grad()
    def restore(self, state):
        for n in self.TENSORS:
            getattr(self, n).copy_(state[n])
        now = self.opt.state_dict()
        now["state"] = {k: {n: v.float() for n, v in s.items()} for k, s in state["adam"].items()}
        self.opt.load_state_dict(now)
        if state["scaler"] and self.scaler.is_enabled():
            self.scaler.load_state_dict(state["scaler"])

    def step(self, x, y, lr):
        x, y = (x.float() - self.mean_in) / self.size_in, y.float() / self.size_out
        with torch.autocast("cuda", dtype=self.dtype):
            pre = F.relu(F.linear(x, self.W_enc, self.b_enc))
        top = pre.flatten().topk(K * len(x), sorted=False)
        acts = torch.zeros_like(pre).flatten().scatter(0, top.indices, top.values).view_as(pre)
        with torch.autocast("cuda", dtype=self.dtype):
            y_hat = acts @ self.W_dec + self.b_dec
        error, total = y - y_hat.float(), (y - y.mean(0)).pow(2).sum()
        missed = error.pow(2).sum() / total
        loss, dead = missed, self.silent > self.dead_after
        if dead.any():                                            # let silent features explain what is still missing
            best = (pre * dead).topk(min(AUX_K, int(dead.sum())), dim=1)
            revive = torch.zeros_like(pre).scatter(1, best.indices, best.values)
            with torch.autocast("cuda", dtype=self.dtype):
                guess = revive @ self.W_dec
            loss = loss + AUX_WEIGHT * (error.detach() - guess.float()).pow(2).sum() / total
        self.scaler.scale(loss).backward()
        self.opt.param_groups[0]["lr"] = lr
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.W_dec.copy_(F.normalize(self.W_dec, dim=1))
            self.silent += len(x)
            self.silent[(acts > 0).any(0)] = 0
        return missed.detach()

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
        # The two big tables are saved in fp16: half the download, and the scores below are measured with it
        return {k: (v.half() if v.dim() == 2 else v.float()).detach().cpu().contiguous() for k, v in w.items()}


@torch.no_grad()
def missed_on(model, rows, trained):
    """{(layer, width): (variance missed, features on)} on held-out text, using the finished (saved-format) weights."""
    parts = [activations(model, [r], sorted({i for i, _ in trained}), 1) for r in rows]
    out = {}
    for (i, width), w in trained.items():
        x, y = (torch.cat([p[i][j] for p in parts]) for j in (0, 1))
        w = {k: v.cuda().float() for k, v in w.items()}
        guess, on = [], 0
        for part in x.split(2048):
            acts = T.encode(w, part)
            guess.append(T.decode(w, acts))
            on += (acts > 0).sum().item()
        out[i, width] = (T.fvu(y.float(), torch.cat(guess)), on / len(x))
    return out


# ---- the run ---------------------------------------------------------------------
def layer_list(text):
    """'0-3,8' -> [0, 1, 2, 3, 8]"""
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return sorted(out)


def job_name(layers):
    return f"{layers[0]}to{layers[-1]}of{len(layers)}"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", required=True)
    a.add_argument("--layers", required=True, help="e.g. 8 or 0-9,12,16")
    a.add_argument("--name", required=True, help="folder for this set of transcoders")
    a.add_argument("--tokens", type=float, required=True, help="training text in millions of tokens")
    a.add_argument("--width", type=int, default=16384, help="features per layer")
    a.add_argument("--also", default="", help="extra sizes to train side by side, as LAYER:WIDTH, e.g. 15:32768")
    a.add_argument("--own-share", type=float, default=OWN_SHARE, help="share of our own transcripts, 0 to 1")
    a.add_argument("--web-file", help="a local parquet file with web text instead of the download (for tests)")
    a.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "transcoders")
    a.add_argument("--deadline", type=float, help="stop cleanly before this time (seconds since 1970)")
    a.add_argument("--finish-by", type=float, help="lower the target if needed to be finished by this time (seconds since 1970)")
    a.add_argument("--kernels", help="folder with flash-linear-attention, if it is not installed normally")
    a.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    a = a.parse_args()

    layers, target = layer_list(a.layers), a.tokens * 1e6
    jobs = [(i, a.width) for i in layers]
    jobs += [tuple(int(v) for v in x.split(":")) for x in a.also.split(",") if x]
    if {i for i, _ in jobs} - set(layers) or len(set(jobs)) < len(jobs):
        raise SystemExit("--also needs layers that are also in --layers, with a different width.")
    folder = a.out / a.name
    folder.mkdir(parents=True, exist_ok=True)
    info_file, checkpoint = folder / f"training_{job_name(layers)}.json", folder / f"checkpoint_{job_name(layers)}.pt"
    settings = {"model": a.model.rstrip("/").split("/")[-1], "jobs": [list(j) for j in jobs], "k": K, "own_share": a.own_share}
    info = json.loads(info_file.read_text()) if info_file.exists() else {"history": []}
    if info.get("finished") and info["settings"] == settings and max(info["tokens"], info.get("requested", 0)) >= target:
        print(f"layers {a.layers}: already finished with {info['tokens'] / 1e6:.0f}M tokens")
        return

    old = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True) if checkpoint.exists() else None
    if old and old["settings"] != settings:
        raise SystemExit(f"{checkpoint} was made with other settings:\n  {old['settings']}\n  {settings}\nMove it away to start again.")
    if not old:
        info = {"history": []}
    step, tokens, at = (old["step"], old["tokens"], old["web"]) if old else (0, 0, (0, 0))
    if old and old.get("requested") == a.tokens * 1e6:
        target = old["target"]                                     # maybe lowered by --finish-by in the earlier run

    if a.kernels:
        sys.path.append(a.kernels)                                 # before transformers is loaded
    model, tok = C.load(a.model)
    trim(model, layers[-1])
    print(f"layers {a.layers}: {'continuing at' if old else 'starting,'} {tokens / 1e6:.1f}M of {target / 1e6:.3g}M tokens, "
          f"model part {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    web = Web(a.web_file, at)
    held = tests(tok, a.own_share, web)
    text = Text(tok, a.own_share, web, seed=step)
    rows = text.pool()
    # The formats and batch sizes are compared before the transcoders exist, and the transcoders need the format
    d, widths = model.config.hidden_size, [w for _, w in jobs]
    reserve = 2 * d * sum(widths) * 12 + max(widths) * (2 * d * 4 + BATCH * 12)      # weights + Adam, one gradient, one step
    dtype, at_once = fastest(model, rows, layers, a.dtype, reserve, [True, False] if find_spec("fla") else [False])
    first = activations(model, rows, layers, at_once)
    trainers = {(i, w): Trainer(*first[i], w, dtype, min(DEAD_AFTER, target / 20)) for i, w in jobs}
    if old:
        for i, w in jobs:
            trainers[i, w].restore(old["trainers"][f"{i}:{w}"])
        del old
    del first
    start, start_tokens, saved_at, save_seconds = time.time(), tokens, None, 60.0
    recent = {j: [] for j in jobs}
    print(f"training with {str(dtype)[6:]}, {at_once} chunks at once, {torch.cuda.memory_allocated() / 1e9:.1f} GB in use", flush=True)

    def save(finished):
        """Weights and scores as they are now, and a checkpoint to continue from. Files are swapped in when complete."""
        nonlocal saved_at, save_seconds
        t = time.time()
        sample = activations(model, text.pool(), layers, at_once)
        for (i, _), trainer in trainers.items():
            trainer.set_threshold(sample[i][0])
        del sample
        trained = {j: trainer.weights() for j, trainer in trainers.items()}
        for (i, w), weights in trained.items():
            place = folder if w == a.width else a.out / f"{a.name}-{w}"
            place.mkdir(exist_ok=True)
            save_file(weights, place / f"layer_{i}.tmp")
            os.replace(place / f"layer_{i}.tmp", place / f"layer_{i}.safetensors")
            (place / "config.yaml").write_text(f"model_name: Qwen/{settings['model']}\nmodel_kind: transcoder_set\n"
                                               "feature_input_hook: mlp.hook_in\nfeature_output_hook: mlp.hook_out\n")
        scores = {n: missed_on(model, r, trained) for n, r in held.items()}
        print(f"saved at {tokens / 1e6:.1f}M tokens. Variance missed on held-out text (features on per token):")
        for i, w in jobs:
            print(f"  layer {i:>2}, {w} features: " + ", ".join(f"{n} {s[i, w][0]:.3f} ({s[i, w][1]:.0f})" for n, s in scores.items()))
        info["history"].append({"tokens": tokens, "missed": {n: {f"{i}:{w}": v for (i, w), v in s.items()} for n, s in scores.items()}})
        if finished:
            checkpoint.unlink(missing_ok=True)
        else:
            torch.save({"settings": settings, "step": step, "tokens": tokens, "target": target, "requested": a.tokens * 1e6, "web": list(web.at),
                        "trainers": {f"{i}:{w}": trainer.state() for (i, w), trainer in trainers.items()}}, checkpoint.with_suffix(".tmp"))
            os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
        info.update(settings=settings, tokens=tokens, steps=step, finished=finished, requested=a.tokens * 1e6, gpu=torch.cuda.get_device_name(),
                    tokens_per_second=(tokens - start_tokens) / max(1.0, t - start))
        info_file.write_text(json.dumps(info, indent=1))
        saved_at, save_seconds = time.time(), time.time() - t
        print(f"  saving took {save_seconds:.0f}s", flush=True)

    while tokens < target:
        acts = activations(model, text.pool(), layers, at_once)
        order = torch.randperm(len(acts[layers[0]][0]), device="cuda")
        for batch in order.split(BATCH):
            if len(batch) < BATCH // 2:
                continue
            lr = LR * min(1, (step + 1) / WARMUP) * min(1, max(0, 1 - tokens / target) / FADE)
            for (i, w), trainer in trainers.items():
                recent[i, w].append(trainer.step(acts[i][0][batch], acts[i][1][batch], lr))
            step, tokens = step + 1, tokens + len(batch)
            if step % 200 == 0 or step == 20:
                rate = (tokens - start_tokens) / (time.time() - start)
                dead = max((t.silent > t.dead_after).float().mean().item() for t in trainers.values())
                print(f"{tokens / 1e6:.1f}M tokens ({rate:.0f}/s, {(target - tokens) / rate / 3600:.1f} h left), missed "
                      + " ".join(f"L{i}{'' if w == a.width else f'/{w}'} {torch.stack(r).mean().item():.2f}" for (i, w), r in recent.items())
                      + f", silent features {dead:.0%}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                recent = {j: [] for j in jobs}
        del acts
        if a.deadline and time.time() + 1.5 * save_seconds + 60 > a.deadline and tokens < target:
            save(finished=False)
            print(f"OUT OF TIME at {tokens / 1e6:.1f}M of {target / 1e6:.3g}M tokens. Run again to continue.", flush=True)
            raise SystemExit(STOPPED)
        if time.time() - (saved_at or start) > (SAVE_MINUTES if saved_at else FIRST_SAVE) * 60 and tokens < target:
            save(finished=False)
            if a.finish_by:
                rate = (tokens - start_tokens) / (time.time() - start)
                possible = tokens + rate * (a.finish_by - time.time() - 2 * save_seconds)
                lower = max(possible, tokens / (1 - FADE))         # the fading always starts from the full learning rate
                if lower < target - 1e6:
                    target = lower
                    print(f"{a.tokens:g}M tokens don't fit in the time: the new target is {target / 1e6:.1f}M", flush=True)
    save(finished=True)
    print(f"FINISHED layers {a.layers}")


if __name__ == "__main__":
    main()
