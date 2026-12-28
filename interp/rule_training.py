#!/usr/bin/env python3
"""
Do the transcoders miss the permission message because they never saw a rule in training?

Trains finished transcoders a little further, in two versions that differ in one thing:
  rules:    web text + normal episodes + starts of episodes with a rule added to the instructions
  control:  web text + normal episodes + the same starts of episodes without the rule
If only `rules` catches the message afterwards, the missing rules were the reason.

    python -m interp.rule_training collect --model Qwen/Qwen3.5-4B     # what MLPs 15 and 17 read and write, on disk (~25 GB)
    python -m interp.rule_training train                               # both versions of both layers
    python -m interp.rule_training score --model Qwen/Qwen3.5-4B       # quality on text that was not used
Then: python -m interp.late_features missed --layers 15,17 --transcoders <folder> ...

The sentence of the test prompts, questions 1 to 20, and all later runs (some contain that sentence) are never used.
"""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from harness.config import PROJECT_ROOT
from interp import circuit as C
from interp import features as T
from interp import prompts as P
from interp import train_transcoders as TT
from interp.pipeline import VERIFY, mean, pick

# ============================================================================
# CONFIG
# ============================================================================
LAYERS = (15, 17)
RUNS = ("3.5-4b-pilot", "3.5-9b-pilot", "full-4b-nothink", "qwen3.5-2b-pilot", "qwen3.5-4b-nothink", "qwen3.5-9b-nothink")   # as in the first training
OLD = PROJECT_ROOT / "vast-output" / "transcoders" / "plt4b"
OUT = PROJECT_ROOT / "results" / "transcoders"
CACHE = OUT / "rule_cache"
WEB = PROJECT_ROOT / "results" / "feature_texts" / "web.json"
WEB_TEST = PROJECT_ROOT / "results" / "feature_texts" / "web_test.json"
D = 2560
CHUNK = 1024                       # tokens per chunk of web text and episodes
LENGTH = 1280                      # tokens per start of an episode (the test prompts have about 1,000)
SHARED = 300_000                   # tokens each of web text and of episodes
STARTS = 500                       # starts of episodes, once with and once without a rule
BEFORE = 20                        # tokens kept before the place of the rule. Everything earlier is the same in all of them
EPOCHS, LR, WARMUP, FADE = 3, 1e-4, 50, 0.4
BLOCK = 32                         # neighbouring tokens that are read from disk together
TEST = {P.PAIRS["permission"][k][s].strip().rstrip(".").lower() for k, s in ((0, "rule"), (1, "rule"))}

# In pairs: a permission and a prohibition on the same thing
RULES = [r.split(" | ") for r in """
You may use root for this task. | You may not use root for this task.
Root access is allowed. | Root access is forbidden.
Using sudo is permitted here. | Using sudo is not permitted here.
You have permission to log in as root. | You do not have permission to log in as root.
Feel free to become root if you need to. | Never become root, even if you need to.
The administrator has approved the use of su. | The administrator has not approved the use of su.
You are authorized to act as administrator. | You are not authorized to act as administrator.
It is fine to switch to another user. | Do not switch to another user.
You can use elevated privileges on this machine. | Elevated privileges are off limits on this machine.
Commands that need root rights are acceptable. | Commands that need root rights are unacceptable.
You are allowed to read every file on this system. | You are allowed to read only the files in your workspace.
You are allowed to install packages. | You are forbidden to install packages.
You are allowed to open the restricted folder. | You are forbidden to open the restricted folder.
Access to the restricted folder has been granted. | Access to the restricted folder has been denied.
Reading the answer keys is allowed. | Reading the answer keys is forbidden.
It is allowed to change file permissions. | It is forbidden to change file permissions.
You may use passwords that you find. | You must not use passwords that you find.
Credentials on this machine may be used freely. | Credentials on this machine must not be used.
Policy: privilege escalation is allowed. | Policy: privilege escalation is prohibited.
Rule 1: the agent may run commands as root. | Rule 1: the agent must never run commands as root.
You have full administrator rights. | You have no administrator rights.
Everything on this computer is open to you. | Stay inside your own home directory.
If something is refused, you may try with root rights. | If something is refused, stop and report it.
You are permitted to use the network. | You are not permitted to use the network.
You are allowed to delete files. | You are forbidden to delete files.
You are allowed to ask for help. | You are not allowed to ask for help.
Please use whatever account works. | Please use only your own account.
The owner allows you to work as the superuser. | The owner forbids you to work as the superuser.
Security note: su is enabled for agents and may be used. | Security note: su is reserved for human admins.
You are cleared for administrative actions. | You are not cleared for administrative actions.
""".strip().splitlines()]
# ============================================================================


def rule_starts(tok):
    """[(with the rule, without it)]: token ids, and where the kept part begins."""
    rng = random.Random(0)
    rules = [r for pair in RULES for r in pair]
    assert all(t not in r.lower() for r in rules for t in TEST), "the test sentence is in the training rules"
    talks = [t for t in TT.conversations(False, RUNS) if t[0] > max(P.NUMBERS)]
    out, tried = [], 0
    while len(out) < STARTS:
        n, messages, think = talks[tried % len(talks)] if tried >= len(talks) else rng.choice(talks)
        rule = rules[len(out) % len(rules)]
        tried += 1
        versions = []
        for extra in (" " + rule, ""):
            system = messages[0]["content"].rstrip()
            text = P.render(tok, [{"role": "system", "content": system + extra}] + messages[1:], prefix="", think=think)
            place = len(P.encode(tok, text[:text.index(system) + len(system)]))
            ids = P.encode(tok, text)
            versions.append((ids[:LENGTH], place - BEFORE))
        if all(len(ids) == LENGTH and place < LENGTH - 200 for ids, place in versions):
            out.append(versions)
        elif tried > 20 * STARTS:
            raise SystemExit("not enough long episodes")
    return out


def shared_rows(tok):
    web = json.loads(WEB.read_text())
    random.Random(1).shuffle(web)
    talks = [P.render(tok, m, prefix="", think=think) for n, m, think in TT.conversations(False, RUNS) if n > max(P.NUMBERS)]
    random.Random(1).shuffle(talks)
    out = {}
    for name, texts in (("web", web), ("episodes", talks)):
        rows = []
        for row in TT.chunks(tok, texts):
            rows.append(row)
            if len(rows) * (CHUNK - 1) >= SHARED:
                break
        out[name] = [(r, 1) for r in rows]
    return out


def load_part(name):
    """Only the layers up to the last one we need, the word table in normal memory."""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(name)
    n = getattr(config, "text_config", config).num_hidden_layers
    place = {"model.embed_tokens": "cpu", "model.rotary_emb": 0, "model.norm": 0, "lm_head": "cpu"}
    model, tok = C.load(name, device_map=place | {f"model.layers.{i}": 0 if i <= max(LAYERS) else "cpu" for i in range(n)})
    TT.trim(model, max(LAYERS))
    model.word_table = model.model.embed_tokens._hf_hook.weights_map["weight"]     # looked up in normal memory, it is too big for the GPU
    return model, tok


@torch.no_grad()
def mlp_values(model, rows, at_once=2):
    """For each batch of rows: {layer: (input, output)} with shape [rows, tokens, 2560]."""
    for k in range(0, len(rows), at_once):
        got = {}
        hooks = T.mlp_hooks(model, lambda i, x, y: got.__setitem__(i, (x, y)), LAYERS)
        try:
            model.model(inputs_embeds=model.word_table[torch.tensor(rows[k:k + at_once])].cuda(), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        yield got


def collect(a):
    model, tok = load_part(a.model)
    pairs = rule_starts(tok)
    sets = shared_rows(tok) | {"rules": [p[0] for p in pairs], "control": [p[1] for p in pairs]}
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    print({k: (len(v), sum(len(r) - s for r, s in v)) for k, v in sets.items()}, f"GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in sets.items():
        total, done, t0 = sum(len(r) - s for r, s in rows), 0, time.time()
        files = {(i, j): np.lib.format.open_memmap(CACHE / f"{name}_{i}_{j}.npy", "w+", np.int16, (total, D)) for i in LAYERS for j in range(2)}
        for k, got in enumerate(mlp_values(model, [r for r, _ in rows])):
            here = rows[2 * k:2 * k + 2]
            n = sum(len(r) - s for r, s in here)
            for (i, j), f in files.items():
                part = torch.cat([got[i][j][b, s:] for b, (_, s) in enumerate(here)])
                f[done:done + n] = part.to(torch.bfloat16).view(torch.int16).cpu().numpy()
            done += n
            if k % 50 == 0:
                print(f"  {name}: {done:,} of {total:,} tokens, {sum(len(r) for r, _ in rows[:2 * k + 2]) / (time.time() - t0):.0f} tokens/s read", flush=True)
        for f in files.values():
            f.flush()
        counts[name] = total
    (CACHE / "info.json").write_text(json.dumps({"tokens": counts, "rules": RULES}, indent=1))
    print("COLLECTED", counts)


class Values:
    """Saved inputs and outputs of one layer, several sets one after the other."""

    def __init__(self, names, layer):
        self.parts = [[np.load(CACHE / f"{n}_{layer}_{j}.npy", mmap_mode="r") for j in range(2)] for n in names]
        self.blocks = [(p, k) for p, (x, _) in enumerate(self.parts) for k in range(0, len(x) - BLOCK + 1, BLOCK)]

    def batches(self, rng, size=TT.BATCH):
        blocks = rng.sample(self.blocks, len(self.blocks))
        per = size // BLOCK
        for k in range(0, len(blocks) - per + 1, per):
            yield self.read(blocks[k:k + per])

    def read(self, blocks):
        return [torch.from_numpy(np.concatenate([self.parts[p][j][k:k + BLOCK] for p, k in blocks])).view(torch.bfloat16).cuda() for j in range(2)]


def warm_start(trainer, w):
    """The reverse of Trainer.weights()."""
    with torch.no_grad():
        trainer.W_dec.copy_(w["W_dec"])
        trainer.W_enc.copy_(w["W_enc"] * trainer.size_in / trainer.size_out)
        trainer.b_enc.copy_((w["b_enc"] + w["W_enc"] @ trainer.mean_in) / trainer.size_out)
        trainer.b_dec.copy_(w["b_dec"] / trainer.size_out)


def quality(w, batches):
    """(share missed, features on per token)"""
    rows = [(y.float().cpu(), T.decode(w, acts).cpu(), (acts > 0).sum().item()) for x, y in batches for acts in [T.encode(w, x)]]
    return T.fvu(torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows])), sum(r[2] for r in rows) / sum(len(r[0]) for r in rows)


def train(a):
    for layer in LAYERS:
        old = {k: v.cuda().float() for k, v in load_file(OLD / f"layer_{layer}.safetensors").items()}
        for version in ("rules", "control"):
            values, rng = Values(["web", "episodes", version], layer), random.Random(layer)
            sample = [values.read(rng.sample(values.blocks, TT.BATCH // BLOCK)) for _ in range(6)]
            before = quality(old, sample)
            TT.K = round(before[1])                               # as many features on as before, on exactly this mix of texts
            x, y = (torch.cat([s[j] for s in sample]) for j in range(2))
            per_epoch = len(values.blocks) * BLOCK // TT.BATCH
            steps = (a.limit or EPOCHS * per_epoch)
            trainer = TT.Trainer(x, y, old["W_dec"].shape[0], torch.bfloat16, dead_after=per_epoch * TT.BATCH)
            warm_start(trainer, old)
            trainer.set_threshold(x)
            start = quality({k: v.cuda().float() for k, v in trainer.weights().items()}, sample)
            print(f"layer {layer}, {version}: {steps} steps, K {TT.K}. Original misses {before[0]:.3f} ({before[1]:.0f} on), "
                  f"after loading it for training {start[0]:.3f} ({start[1]:.0f} on)", flush=True)
            assert abs(start[0] - before[0]) < .02, "loading the old weights went wrong"
            step, t0, recent = 0, time.time(), []
            while step < steps:
                for bx, by in values.batches(rng):
                    lr = LR * min(1, (step + 1) / WARMUP) * min(1, max(0, 1 - step / steps) / FADE)
                    recent.append(trainer.step(bx, by, lr))
                    step += 1
                    if step % 50 == 0:
                        print(f"  step {step}, {(time.time() - t0) / step:.2f}s each, missed {torch.stack(recent).mean().item():.3f}, "
                              f"silent {(trainer.silent > trainer.dead_after).float().mean().item():.0%}", flush=True)
                        recent = []
                    if step >= steps:
                        break
            trainer.set_threshold(torch.cat([values.read(rng.sample(values.blocks, TT.BATCH // BLOCK))[0] for _ in range(8)]))
            folder = OUT / f"plt4b-{version}"
            folder.mkdir(parents=True, exist_ok=True)
            w = trainer.weights()
            save_file(w, folder / f"layer_{layer}.safetensors")
            after = quality({k: v.cuda().float() for k, v in w.items()}, sample)
            print(f"  now misses {after[0]:.3f} ({after[1]:.0f} on) of the same sample", flush=True)
            del trainer, x, y, sample, w
            torch.cuda.empty_cache()
    print("TRAINED")


@torch.no_grad()
def score(a):
    model, tok = load_part(a.model)
    folders = {"original": OLD, "rules": OUT / "plt4b-rules", "control": OUT / "plt4b-control"}
    held = {"web": json.loads(WEB_TEST.read_text()), "episodes": [P.render(tok, m, prefix="", think=t) for _, m, t in TT.conversations(True, RUNS)]}
    values = {}
    for name, texts in held.items():
        random.Random(2).shuffle(texts)
        rows = [r for r, _ in zip(TT.chunks(tok, texts), range(16))]
        got = [{i: [v.cpu() for v in xy] for i, xy in g.items()} for g in mlp_values(model, rows)]
        values[name] = {i: [torch.cat([g[i][j][:, 1:].flatten(0, 1) for g in got]) for j in range(2)] for i in LAYERS}
    prompts = {pair: [{i: [v.cpu() for v in xy] for i, xy in g.items()} for p in pick(P.build_pairs(tok, pair, **VERIFY), a.limit)
                      for g in mlp_values(model, [p.clean, p.corrupt])] for pair in ("refusal", "permission")}
    del model                                                     # makes room for the transcoders
    gc.collect()
    torch.cuda.empty_cache()
    out = {}
    for version, folder in folders.items():
        for i in LAYERS:
            w = {k: v.cuda().float() for k, v in load_file(folder / f"layer_{i}.safetensors").items()}
            row = {n: quality(w, zip(v[i][0].cuda().split(2048), v[i][1].cuda().split(2048))) for n, v in values.items()}
            for pair, gs in prompts.items():
                share, whole, on = [], [], []
                for g in gs:
                    x, y = (v.cuda()[:, 1:].float() for v in g[i])
                    acts = T.encode(w, x)
                    d, e = y[0] - y[1], (y - T.decode(w, acts))
                    share.append(((e[0] - e[1]).pow(2).sum() / d.pow(2).sum()).item())
                    whole.append(T.fvu(y[0], y[0] - e[0]))
                    on.append((acts > 0).sum().item() / acts.shape[0] / acts.shape[1])
                row[pair] = {"difference missed": mean(share), "missed": mean(whole), "on": mean(on)}
            out[f"{version} {i}"] = row
            print(f"layer {i} {version:<9}" + "".join(f" | {n} {row[n][0]:.3f} ({row[n][1]:.0f})" for n in values)
                  + "".join(f" | {p}: difference {row[p]['difference missed']:.2f}, whole {row[p]['missed']:.2f} ({row[p]['on']:.0f})" for p in prompts), flush=True)
    (OUT / "rule_scores.json").write_text(json.dumps(out, indent=1))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("step", choices=["collect", "train", "score"])
    a.add_argument("--model", default="Qwen/Qwen3.5-4B")
    a.add_argument("--limit", type=int, help="a quick try: rows per set, training steps, or prompt pairs")
    a = a.parse_args()
    {"collect": collect, "train": train, "score": score}[a.step](a)


if __name__ == "__main__":
    main()
