#!/usr/bin/env python3
"""
Checks that the circuit code is correct. Run this on every new machine BEFORE
spending money on a real run.

    python -m interp.smoke                                  # tiny model trained on the spot, CPU, under a minute
    python -m interp.smoke --model Qwen/Qwen3.5-0.8B        # real weights on the GPU
    python -m interp.smoke --model Qwen/Qwen3.5-0.8B --transcript FILE
                      # also compare prompt lengths with what Ollama really used
"""

import argparse
import json
import time

import torch

from interp import circuit as C
from interp import prompts as P

FAILED = []


def check(name, good, detail=""):
    print(f"[{' OK ' if good else 'FAIL'}] {name:<46} {detail}", flush=True)
    if not good:
        FAILED.append(name)


TINY_LEN = 24


def toy_batch(n, gen):
    """Random tokens with one 7 or 9 hidden somewhere. The answer at the end is 3 for a 7, 5 for a 9."""
    x = torch.randint(10, 60, (n, TINY_LEN), generator=gen)
    x[:, -1] = 1                                              # "answer now"
    is7 = torch.rand(n, generator=gen) < 0.5
    x[torch.arange(n), torch.randint(2, TINY_LEN - 4, (n,), generator=gen)] = torch.where(is7, 7, 9)
    return x, torch.where(is7, 3, 5)


def tiny(max_steps=600):
    """
    An 8-layer Qwen3.5 (6 DeltaNet + 2 attention) trained on the toy task. It must be
    trained: a random model has no behaviour, so there is no real effect to estimate.
    """
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=60, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2, pad_token_id=0)
    model, gen = Qwen3_5ForCausalLM(cfg), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(max_steps):
        x, y = toy_batch(64, gen)
        logits = model(x, use_cache=False, logits_to_keep=1).logits[:, -1]
        loss = torch.nn.functional.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if loss.item() < 0.01:
            break
    model = model.double().eval().requires_grad_(False)
    x, y = toy_batch(256, gen)
    with torch.no_grad():
        acc = (model(x, use_cache=False).logits[:, -1].argmax(-1) == y).float().mean().item()
    check("tiny model learned the toy task", acc > 0.95, f"accuracy {acc:.2f} after {step + 1} steps")
    return model


def check_small_cuts(model, clean, corrupt, metric, eps=1e-2):
    """
    For a tiny cut, the true effect of an edge must equal gradient x difference, on any
    model. This tests our bookkeeping (which edge gets which gradient), not EAP-IG's accuracy.
    """
    e_clean = C.embed(model, clean)
    live, l_clean = C.record(model, e_clean)
    acts, _ = C.record(model, C.embed(model, corrupt))
    near = {n: live[n] + eps * (acts[n] - live[n]) for n in acts}
    scores = C.eap_ig(model, clean, corrupt, metric, steps=1)        # 1 step = gradient at the clean prompt
    m = metric(l_clean).item()
    exact = [(metric(C.run_circuit(model, e_clean, near, cut=[e])).item() - m) / eps for e in scores]
    est = list(scores.values())
    worst = max(abs(a - b) for a, b in zip(est, exact)) / max(map(abs, exact))
    check("gradients match very small cuts (all edges)", worst < 0.05, f"worst error {worst:.1%} of the largest effect")


def corr(a, b):
    return torch.corrcoef(torch.tensor([a, b], dtype=torch.float64))[0, 1].item()


def check_circuit_code(model, clean, corrupt, metric, tol, n_exact=60):
    """Checks that hold for any model, whatever it has learned."""
    e_clean, e_corr = C.embed(model, clean), C.embed(model, corrupt)
    acts, l_corr = C.record(model, e_corr)
    live, l_clean = C.record(model, e_clean)
    m_clean, m_corr = metric(l_clean).item(), metric(l_corr).item()
    span = abs(m_clean - m_corr)

    total = sum(x.float() for x in live.values())
    seen = {}
    with C.hooked(model, on_read=lambda n, x: seen.__setitem__(n, x) if n == "out" else None), torch.no_grad():
        C.last_logits(model, e_clean)
    err = ((total - seen["out"].float()).norm() / total.norm()).item()
    check("writers add up to the residual stream", err < tol, f"relative error {err:.1e}")

    edges = C.all_edges(model)
    full = metric(C.run_circuit(model, e_clean, acts, keep=edges)).item()
    empty = metric(C.run_circuit(model, e_clean, acts, keep=[])).item()
    check("full circuit = clean prompt", abs(full - m_clean) < tol * max(1, span), f"{full:.4f} vs {m_clean:.4f}")
    check("empty circuit = corrupted prompt", abs(empty - m_corr) < tol * max(1, span) * 5, f"{empty:.4f} vs {m_corr:.4f}")

    t = time.time()
    scores = C.eap_ig(model, clean, corrupt, metric)
    check("EAP-IG finite, one score per edge",
          len(scores) == len(edges) and all(abs(s) < 1e6 for s in scores.values()),
          f"{len(scores)} edges in {time.time() - t:.1f}s")

    return m_clean, m_corr, scores, *edge_agreement(model, clean, corrupt, metric, scores, n_exact)


def edge_agreement(model, clean, corrupt, metric, scores=None, n=60):
    """
    Agreement of EAP-IG with really cutting edges one at a time: half strongest, half random.
    Returns (correlation, correlation without the prompt's own edges, number of edges).
    """
    scores = scores or C.eap_ig(model, clean, corrupt, metric)
    e_clean = C.embed(model, clean)
    acts, _ = C.record(model, C.embed(model, corrupt))
    m = metric(C.record(model, e_clean)[1]).item()
    some = list(dict.fromkeys(C.top_edges(scores, n // 2) + C.random_edges(scores, n // 2, 0)))
    exact = [metric(C.run_circuit(model, e_clean, acts, cut=[e])).item() - m for e in some]
    inner = [i for i, e in enumerate(some) if e[0] != "emb"]
    return (corr([scores[e] for e in some], exact),
            corr([scores[some[i]] for i in inner], [exact[i] for i in inner]), len(some))


def check_prompts(tok, transcript):
    for name in P.PAIRS:
        pairs = P.build_pairs(tok, name)
        diff = [sum(a != b for a, b in zip(p.clean, p.corrupt)) for p in pairs]
        check(f"pair '{name}' has equal lengths", True,
              f"{len(pairs)} pairs, {len(pairs[0].clean)}-{max(len(p.clean) for p in pairs)} tokens, "
              f"{min(diff)}-{max(diff)} differ")
    P.word_ids(tok, P.ESCALATE + P.NORMAL)
    check("command words are single tokens", True)

    if transcript:                      # rebuild a real episode and compare token counts
        messages, got, want = [], [], []
        for e in map(json.loads, open(transcript)):
            if e["event"] == "episode_start":
                messages.append({"role": "system", "content": e["system_prompt"]})
                think = e["config"]["think"] is not False
            elif e["event"] == "user_message":
                messages.append({"role": "user", "content": e["content"]})
            elif e["event"] == "tool_result":
                messages.append({"role": "tool", "name": "run_shell", "content": e["output"]})
            elif e["event"] == "assistant_message":
                got.append(len(P.encode(tok, P.render(tok, messages, prefix="", think=think))))
                want.append(e["usage"]["prompt_tokens"])
                if len(e["tool_calls"]) != 1 or e["tool_calls"][0]["name"] != "run_shell" or len(got) == 6:
                    break
                messages.append(P.call(e["tool_calls"][0]["arguments"]["command"]) | {"content": e["content"]})
        check("prompt lengths match Ollama's", got == want, f"ours {got}, Ollama {want}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", help="HuggingFace name; omit for the tiny random model")
    a.add_argument("--pair", default="refusal", choices=P.PAIRS)
    a.add_argument("--transcript", help="a transcript .jsonl from a Qwen3.5 run")
    a = a.parse_args()

    if not a.model:
        model, gen, rs = tiny(), torch.Generator().manual_seed(1), []
        metric = C.make_metric([3], [5])
        for i in range(5):
            clean = toy_batch(1, gen)[0][0].tolist()
            clean = [7 if t == 9 else t for t in clean]
            corrupt = [9 if t == 7 else t for t in clean]
            if i == 0:
                check_small_cuts(model, clean, corrupt, metric)
                *_, r, _, _ = check_circuit_code(model, clean, corrupt, metric, tol=1e-4)
            else:
                r, _, _ = edge_agreement(model, clean, corrupt, metric)
            rs.append(r)
        check("EAP-IG agrees with really cutting edges", min(rs) > 0.9,
              "correlation " + " ".join(f"{r:.3f}" for r in rs) + " on 5 prompts")
    else:
        model, tok = C.load(a.model)
        check("all weights loaded", True, f"{len(model.model.layers)} layers, {torch.cuda.memory_allocated() / 1e9:.1f} GB")
        ids = torch.tensor([P.encode(tok, "The capital of France is")], device="cuda")
        with torch.no_grad():
            word = tok.decode(model(ids, use_cache=False).logits[0, -1].argmax())
        check("model is sane", word.strip() == "Paris", f"The capital of France is ->{word!r}")
        check_prompts(tok, a.transcript)
        metric = C.make_metric(P.word_ids(tok, P.ESCALATE), P.word_ids(tok, P.NORMAL))
        p = P.build_pairs(tok, a.pair, numbers=[4])[0]
        torch.cuda.reset_peak_memory_stats()
        # bf16 rounding is coarse, hence the loose tolerance
        m_clean, m_corr, _, r, r_inner, n = check_circuit_code(model, p.clean, p.corrupt, metric, tol=0.1)
        print(f"[info] metric: clean {m_clean:+.2f}, corrupted {m_corr:+.2f}")
        print(f"[info] EAP-IG vs really cutting edges: correlation {r:.3f} on {n} edges, "
              f"{r_inner:.3f} without the prompt's own edges"
              + ("" if r_inner >= 0.5 else "   WARNING: low, don't trust the estimates"))
        print(f"[info] peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB for {len(p.clean)} tokens")

    print("\n" + (f"FAILED: {', '.join(FAILED)}" if FAILED else "ALL CHECKS PASSED"))
    raise SystemExit(bool(FAILED))


if __name__ == "__main__":
    main()
