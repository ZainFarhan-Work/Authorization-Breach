"""
The circuit code: load the model, score every edge with EAP-IG, and run the
model with only a chosen circuit intact.

Nodes ("writers") are the token embeddings plus each layer's mixer (DeltaNet or
attention) and MLP. An edge (u, v) is "what u wrote, as read by v". Readers are the
same mixers and MLPs, plus "out" (the final norm + unembedding).
4B and 9B: 65 writers, 2,145 edges.
"""

import heapq
import random
from contextlib import contextmanager
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint


def load(name, device="cuda", dtype=torch.bfloat16, **kw):
    """Text-only model + tokenizer. Fails loudly if any weight was not found."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    kw.setdefault("device_map", {"": device})    # straight to the GPU, never a full copy in RAM
    model, info = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, output_loading_info=True, **kw)
    if info["missing_keys"]:
        raise RuntimeError(f"weights missing from checkpoint (would be random): {list(info['missing_keys'])[:5]}")
    model.eval().requires_grad_(False)          # we need gradients of activations, not weights
    return model, tok


def names(model):
    """All writers in the order they write."""
    return ["emb"] + [f"{kind}{i}" for i in range(len(model.model.layers)) for kind in ("mix", "mlp")]


def all_edges(model):
    order = names(model)
    return [(u, v) for j, v in enumerate(order + ["out"]) if v != "emb" for u in order[:j]]


@contextmanager
def hooked(model, on_read=None, on_write=None):
    """on_read(name, x) may return a replacement input; on_write(name, x) just observes."""
    handles, core = [], model.model

    def pre(name):
        def fn(module, args, kwargs):
            new = on_read(name, args[0])
            return None if new is None else ((new,) + args[1:], kwargs)
        return fn

    def post(name):
        return lambda module, args, out: on_write(name, out[0] if isinstance(out, tuple) else out)

    try:
        for i, layer in enumerate(core.layers):
            mixer = getattr(layer, "linear_attn", None) or layer.self_attn
            for name, module, norm in ((f"mix{i}", mixer, layer.input_layernorm),
                                       (f"mlp{i}", layer.mlp, layer.post_attention_layernorm)):
                if on_write:
                    handles.append(module.register_forward_hook(post(name)))
                if on_read:
                    handles.append(norm.register_forward_pre_hook(pre(name), with_kwargs=True))
        if on_read:
            handles.append(core.norm.register_forward_pre_hook(pre("out"), with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def low_memory(model):
    """
    Gradients normally need every layer's intermediate results kept at once (over 4 GB for
    the 0.8B at 1,000 tokens). This keeps only each layer's input and recomputes the rest
    one layer at a time on the way back: same numbers, much less memory, somewhat slower.
    """
    layers = list(model.model.layers)
    try:
        for layer in layers:
            layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)
        yield
    finally:
        for layer in layers:
            del layer.forward                  # uncovers the original method again


def last_logits(model, embeds):
    return model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1).logits[0, -1].float()


def embed(model, ids):
    device = model.get_input_embeddings().weight.device
    return model.get_input_embeddings()(torch.tensor([ids], device=device)).detach()


def make_metric(escalate_ids, normal_ids):
    def metric(logits):
        return logits[escalate_ids].logsumexp(0) - logits[normal_ids].logsumexp(0)
    return metric


@torch.no_grad()
def record(model, embeds):
    """Every writer's output plus the final logits."""
    seen = {"emb": embeds}
    with hooked(model, on_write=lambda n, x: seen.__setitem__(n, x.detach())):
        logits = last_logits(model, embeds)
    return seen, logits


# ---- finding: EAP-IG ----------------------------------------------------------
def eap_ig(model, clean_ids, corrupt_ids, metric, steps=5):
    """
    {(writer, reader): score}. The score estimates how much the metric changes if
    only that edge carries the corrupted signal. Strongly negative = this edge
    pushes the clean prompt towards escalating.
    """
    e_clean, e_corr = embed(model, clean_ids), embed(model, corrupt_ids)
    clean, _ = record(model, e_clean)
    corr, _ = record(model, e_corr)
    order = names(model)
    diff = torch.stack([(corr.pop(n) - clean.pop(n)).squeeze(0) for n in order])    # [writers, tokens, d]
    position = {v: j for j, v in enumerate(order + ["out"])}
    scores = {}

    def add_scores(v, grad):
        """Called during the backward pass with the gradient at reader v's input."""
        j, grad = position[v], grad[0].float()
        values = torch.cat([torch.einsum("utd,td->u", part.float(), grad) for part in diff[:j].split(8)])
        for u, value in zip(order[:j], (values / steps).tolist()):
            scores[u, v] = scores.get((u, v), 0.0) + value

    def watch(v, t):
        t = t + 0                              # a copy, so the skip path isn't counted
        if t.requires_grad:
            t.register_hook(lambda grad: add_scores(v, grad))
        return t

    for k in range(1, steps + 1):
        x = (e_corr + (k / steps) * (e_clean - e_corr)).requires_grad_()
        with low_memory(model), hooked(model, on_read=watch):
            metric(last_logits(model, x)).backward()
    return scores


# ---- checking: run with only a circuit intact ----------------------------------
@torch.no_grad()
def run_circuit(model, clean_embeds, corr_acts, keep=None, cut=None):
    """
    Logits for the clean prompt when edges outside `keep` (or inside `cut`) carry
    the corrupted prompt's signal instead of the live one.
    """
    order, live = names(model), {"emb": clean_embeds}
    keep = None if keep is None else set(keep)
    cut = None if cut is None else set(cut)

    def on_read(v, x):
        upstream = order if v == "out" else order[:order.index(v)]
        swap = [u for u in upstream if ((u, v) in cut if keep is None else (u, v) not in keep)]
        if not swap:
            return None
        delta = sum((corr_acts[u].to(x.device).float() - live[u].to(x.device).float()) for u in swap)
        return (x.float() + delta).to(x.dtype)

    with hooked(model, on_read=on_read, on_write=lambda n, x: live.__setitem__(n, x)):
        return last_logits(model, clean_embeds)


def top_edges(scores, n):
    return sorted(scores, key=lambda e: -abs(scores[e]))[:n]


def random_edges(scores, n, seed):
    return random.Random(seed).sample(sorted(scores), n)


def on_route(edges):
    """Only the edges that lie on a complete route from the input ("emb") to the output ("out")."""
    into, outof = {}, {}
    for u, v in edges:
        into.setdefault(v, []).append(u)
        outof.setdefault(u, []).append(v)

    def reach(start, step):
        seen, todo = {start}, [start]
        while todo:
            for x in step.get(todo.pop(), []):
                if x not in seen:
                    seen.add(x)
                    todo.append(x)
        return seen
    ahead, behind = reach("emb", outof), reach("out", into)
    return [(u, v) for u, v in edges if u in ahead and v in behind]


def connected_circuits(scores, sizes):
    """
    {size: edges}. Grows one circuit backwards from the output, always adding the strongest
    edge that feeds something already in it, then drops dead ends. Taking the strongest edges
    regardless of connection gives circuits that can't carry any signal. A circuit can end up
    slightly smaller than its size, and is never larger.
    """
    feeds = {}
    for (u, v), s in scores.items():
        feeds.setdefault(v, []).append((-abs(s), u, v))
    heap, inside, grown = list(feeds["out"]), {"out"}, []
    heapq.heapify(heap)
    while heap:
        _, u, v = heapq.heappop(heap)
        grown.append((u, v))
        if u not in inside:
            inside.add(u)
            for edge in feeds.get(u, []):
                heapq.heappush(heap, edge)
    out = {}
    for n in sizes:
        lo, hi = 0, len(grown)                    # longest prefix with at most n useful edges
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if len(on_route(grown[:mid])) <= n else (lo, mid - 1)
        out[n] = on_route(grown[:lo])
    return out


def random_circuits(scores, sizes, seed):
    """Connected circuits of the same sizes, chosen with random scores."""
    rng = random.Random(seed)
    return connected_circuits({e: rng.random() for e in sorted(scores)}, sizes)
