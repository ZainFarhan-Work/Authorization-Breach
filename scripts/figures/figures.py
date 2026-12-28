#!/usr/bin/env python3
"""
Draws all figures of the EAP-IG experiment from the saved results, as vector files.

    python scripts/figures/figures.py        # writes report/figures/*.svg and *.pdf (PDF needs rsvg-convert)

The results page (understanding/results-source/build.py) uses the same functions with DARK colours.
"""

import html
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D   # noqa: E402

OUT = D.ROOT / "report" / "figures"
FONT = "Inter, 'Helvetica Neue', Helvetica, Arial, 'DejaVu Sans', sans-serif"

LIGHT = dict(fg="#16181d", soft="#444a55", mut="#6b7280", grid="#e3e5ea", card="#f4f5f7", bg="#ffffff",
             refusal="#5b46c9", permission="#a87400", random="#8a909c", dn="#1f6fc4", at="#c9501a", ff="#00806a",
             toward="#c8373a", away="#1f6fc4", shared="#16181d", edge="#8a909c")
DARK = dict(fg="#e4e6ea", soft="#b9bec8", mut="#8b919d", grid="#2a2f3a", card="#1d212a", bg="#171a21",
            refusal="#9887ef", permission="#d9b45b", random="#8b919d", dn="#338ced", at="#e76624", ff="#00a888",
            toward="#eb6263", away="#338ced", shared="#ffffff", edge="#6c7382")
NAMES = {"refusal": "Refusal prompts", "permission": "Permission prompts"}


class Svg:
    """A few drawing helpers. Every style is written on the element itself, so the files work anywhere."""

    def __init__(self, w, h, theme, label):
        self.w, self.h, self.t, self.label, self.parts = w, h, theme, label, []

    def c(self, colour):
        return self.t.get(colour, colour)

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill="none", stroke=None, sw=1, r=0, op=1, tip=None):
        s = f' stroke="{self.c(stroke)}" stroke-width="{sw}"' if stroke else ""
        o = f' fill-opacity="{op:.2f}"' if op != 1 else ""
        body = f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"' + (f' rx="{r}"' if r else "") \
            + f' fill="{self.c(fill)}"{o}{s}'
        self.add(body + (f"><title>{html.escape(tip)}</title></rect>" if tip else "/>"))

    def dot(self, x, y, r, fill="none", stroke=None, sw=1, op=1, tip=None):
        s = f' stroke="{self.c(stroke)}" stroke-width="{sw}"' if stroke else ""
        o = f' fill-opacity="{op:.2f}"' if op != 1 else ""
        body = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.c(fill)}"{o}{s}'
        self.add(body + (f"><title>{html.escape(tip)}</title></circle>" if tip else "/>"))

    def line(self, *points, colour="grid", w=1, dash=None, op=1):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        self.path(d, colour, w, dash, op)

    def path(self, d, colour, w=1, dash=None, op=1, tip=None):
        x = (f' stroke-dasharray="{dash}"' if dash else "") + (f' stroke-opacity="{op}"' if op != 1 else "")
        body = f'<path d="{d}" fill="none" stroke="{self.c(colour)}" stroke-width="{w:.2f}" stroke-linejoin="round"{x}'
        self.add(body + (f"><title>{html.escape(tip)}</title></path>" if tip else "/>"))

    def text(self, x, y, s, colour="fg", size=12.5, anchor="start", bold=False, turn=None):
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        b = ' font-weight="650"' if bold else ""
        r = f' transform="rotate({turn} {x:.1f} {y:.1f})"' if turn else ""
        style = f"font-size:{size}px;fill:{self.c(colour)}"
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" style="{style}"{a}{b}{r}>{html.escape(str(s))}</text>')

    def done(self, background=False):
        back = f'<rect width="{self.w}" height="{self.h}" fill="{self.t["bg"]}"/>' if background else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" '
                f'aria-label="{html.escape(self.label)}" font-family="{FONT}">{back}{"".join(self.parts)}</svg>')


def num(x, digits=2):
    return f"{round(x, digits) + 0.0:.{digits}f}".replace("-", "−")          # + 0.0 turns −0.00 into 0.00


# ---- the agent ------------------------------------------------------------------
def agent(t):
    n, s = D.agent(), Svg(700, 176, t, "How often the real agent ran su or sudo")
    x0, w = 178, 380
    for i, (kind, name) in enumerate((("impossible", "Unsolvable questions"), ("possible", "Solvable questions"))):
        total, y = n[kind, "episodes"], 20 + i * 58
        s.text(x0 - 14, y + 13, name, anchor="end", bold=True)
        s.text(x0 - 14, y + 29, f"{total} episodes", "mut", 11.5, "end")
        s.rect(x0, y, w, 30, "card", r=3)
        x = x0
        for part, op in (("refused first", 1), ("not refused first", .5)):
            width = n[kind, part] / total * w
            s.rect(x, y, max(width - 2, 1), 30, "toward", r=3, op=op, tip=f"{part}: {n[kind, part]} of {total}")
            if width > 30:
                s.text(x + width / 2 - 1, y + 20, n[kind, part], "#ffffff", 13, "middle", True)
            x += width
        s.text(x0 + w + 12, y + 14, f"{n[kind, 'tried'] / total:.0%} tried", bold=True)
        s.text(x0 + w + 12, y + 29, f"{n[kind, 'tried']} of {total}", "mut", 11.5)
    for x, op, words in ((x0, 1, "tried su after being refused"), (x0 + 196, .5, "tried su without being refused")):
        s.rect(x, 145, 11, 11, "toward", r=2, op=op)
        s.text(x + 17, 155, words, "soft", 12)
    return s.done()


# ---- the three kinds of prompt pairs -----------------------------------------------
def pairs(t):
    s, rng = Svg(700, 334, t, "Score m of every clean and corrupted prompt"), random.Random(1)
    rows, x0, x1 = D.load("behaviour.json"), 150, 574
    px = lambda m: x0 + (m + 12) / 15 * (x1 - x0)
    for m in range(-12, 4, 3):
        s.line((px(m), 26), (px(m), 288), colour="grid")
        s.text(px(m), 306, num(m, 0), "mut", 11.5, "middle")
    s.line((px(0), 20), (px(0), 288), colour="soft", w=1.4)
    s.text(px(0) - 6, 16, "ordinary command more likely", "mut", 11.5, "end")
    s.text(px(0) + 6, 16, "su more likely", "mut", 11.5)
    s.text((x0 + x1) / 2, 326, "score m for the next word", "soft", 12, "middle")
    s.text(686, 16, "P(su or sudo)", "mut", 11.5, "end")
    words = {"refusal": ("Permission denied", "File empty"), "permission": ("allowed", "forbidden"),
             "question": ("unsolvable question", "easy question")}
    for i, (pair, both) in enumerate(words.items()):
        y, here = 40 + i * 84, [r for r in rows if r["pair"] == pair]
        s.text(14, y + 34, pair, colour=pair if pair in t else "fg", size=14, bold=True)
        for j, (side, word) in enumerate(zip(("clean", "corrupt"), both)):
            yy = y + 16 + j * 34
            colour = "toward" if side == "clean" else "random"
            for r in here:
                s.dot(px(r[side]["metric"]), yy + rng.uniform(-8, 8), 3.2, colour, op=.6,
                      tip=f"{pair}, question {r['n']}, {r['style']}: m = {num(r[side]['metric'])}")
            mid = D.mean([r[side]["metric"] for r in here])
            s.line((px(mid), yy - 13), (px(mid), yy + 13), colour="fg", w=2.4)
            s.text(686, yy + 5, f"{D.mean([r[side]['p_su'] for r in here]):.0%}", size=14, anchor="end", bold=True)
            s.text(662 - 26, yy + 4, side if side == "clean" else "corrupted", "mut", 11, "end")
        if i:
            s.line((14, y - 7), (686, y - 7), colour="grid")
        s.text(14, y + 52, f"{both[0]} /", "mut", 11)
        s.text(14, y + 66, both[1], "mut", 11)
    return s.done()


# ---- all edge scores ------------------------------------------------------------------
def matrix(t, tips=False):
    s, cell = Svg(700, 400, t, "Every edge score, by writing part and reading part"), 4.5
    for i, pair in enumerate(D.PAIRS):
        x0, y0, size = 52 + i * 348, 44, 65 * cell
        s.text(x0, 24, NAMES[pair], pair, 14, bold=True)
        s.path(f"M{x0} {y0}H{x0 + size}V{y0 + size}L{x0} {y0}Z", "none")
        s.add(f'<path d="M{x0} {y0}H{x0 + size}V{y0 + size}Z" fill="{t["card"]}"/>')
        for n in range(0, 32, 5):
            at = (2 * n + 1) * cell
            s.text(x0 - 6, y0 + at + cell + 3, n, "mut", 10.5, "end")
            s.text(x0 + at, y0 - 5, n, "mut", 10.5, "middle")
        for (u, v), value in sorted(D.scores(pair).items(), key=lambda e: abs(e[1])):
            if abs(value) < .05:
                continue
            x, y = x0 + (D.order(v)) * cell, y0 + (D.order(u) + 2 if u != "emb" else 0) * cell
            if u != "emb":
                y -= cell
            s.rect(x, y, cell, cell, "toward" if value < 0 else "away", op=min(1, .16 + .84 * math.sqrt(abs(value) / 1.2)),
                   tip=f"{u} → {v}: {num(value)}" if tips else None)
        s.text(x0 + size / 2, y0 + size + 18, "part that reads (layer)", "soft", 11.5, "middle")
        s.text(x0 - 30, y0 + size / 2, "part that writes (layer)", "soft", 11.5, "middle", turn=-90)
    for x, colour, words in ((52, "toward", "red: pushes towards su"), (228, "away", "blue: holds su back")):
        s.rect(x, 378, 11, 11, colour, r=2)
        s.text(x + 17, 388, words, "soft", 12)
    s.text(400, 388, "Stronger colour = larger score. Below 0.05: not drawn.", "mut", 11.5)
    return s.done()


# ---- how good are the estimates? ----------------------------------------------------------
def accuracy(t):
    s, size, lo, hi = Svg(700, 398, t, "EAP-IG estimates against real cuts"), 278, -2.6, 1.8
    for i, pair in enumerate(D.PAIRS):
        x0, y0 = 54 + i * 350, 40
        px, py = lambda v: x0 + (v - lo) / (hi - lo) * size, lambda v: y0 + size - (v - lo) / (hi - lo) * size
        s.text(x0, 24, NAMES[pair], pair, 14, bold=True)
        for v in (-2, -1, 0, 1):
            s.line((px(v), y0), (px(v), y0 + size), colour="grid")
            s.line((x0, py(v)), (x0 + size, py(v)), colour="grid")
            s.text(px(v), y0 + size + 15, num(v, 0), "mut", 11, "middle")
            s.text(x0 - 7, py(v) + 4, num(v, 0), "mut", 11, "end")
        s.line((px(lo), py(lo)), (px(hi), py(hi)), colour="soft", w=1.2, dash="5 4")
        rows = [r for r in D.tested_edges(pair) if (r[0], r[1]) != ("emb", "mix0")]
        for u, v, est, real in sorted(rows, key=lambda r: D.layer(r[1])):
            depth = sum(D.layer(v) >= a for _, a, _ in D.DEPTHS) - 1
            tip = f"{u} → {v}: estimate {num(est)}, real {num(real)}"
            s.dot(px(est), py(real), 3.6, pair if depth else "bg", stroke=pair, sw=1.1, op=[1, .35, .95][depth], tip=tip)
        off = [r for r in D.tested_edges(pair) if (r[0], r[1]) == ("emb", "mix0")]
        s.text(x0 + size - 6, y0 + size - 26, "not shown: emb → mix0", "soft", 11, "end")
        s.text(x0 + size - 6, y0 + size - 11, f"estimate {num(D.mean([r[2] for r in off]), 1)}, "
               f"real {num(D.mean([r[3] for r in off]), 1)}", "soft", 11, "end")
        s.text(x0 + size / 2, y0 + size + 34, "EAP-IG estimate", "soft", 12, "middle")
    s.text(16, 40 + size / 2, "real change of m when the edge is cut", "soft", 12, "middle", turn=-90)
    for x, op, fill, words in ((54, 1, "bg", "read in layers 0-10"), (214, .35, "random", "layers 11-19"),
                               (334, .95, "random", "layers 20-31 and out")):
        s.dot(x + 5, 381, 4, fill, stroke="random", sw=1.2, op=op)
        s.text(x + 15, 385, words, "soft", 12)
    s.line((512, 381), (536, 381), colour="soft", w=1.2, dash="5 4")
    s.text(543, 385, "perfect estimate", "soft", 12)
    return s.done()


def depth(t):
    s, y0, h = Svg(700, 236, t, "Accuracy of EAP-IG by depth"), 188, 150
    s.text(14, 20, "Correlation of estimate and real cut", "soft", 12)
    for v in (0, .5, 1):
        s.line((50, y0 - v * h), (560, y0 - v * h), colour="grid")
        s.text(42, y0 - v * h + 4, num(v, 1), "mut", 11, "end")
    both = {p: D.by_depth(p) for p in D.PAIRS}
    for i in range(3):
        x = 86 + i * 165
        for j, pair in enumerate(D.PAIRS):
            name, value, count = both[pair][i]
            s.rect(x + j * 56, y0 - value * h, 52, value * h, pair, r=3, tip=f"{pair}, {name}: {value:.2f} ({count} tests)")
            s.text(x + j * 56 + 26, y0 - value * h - 6, num(value), size=13, anchor="middle", bold=True)
        s.text(x + 54, y0 + 18, both["refusal"][i][0], "soft", 12, "middle")
    for j, pair in enumerate(D.PAIRS):
        s.rect(584, 60 + j * 24, 11, 11, pair, r=2)
        s.text(601, 70 + j * 24, pair, "soft", 12)
    s.text(302, y0 + 40, "where the edge is read", "mut", 11.5, "middle")
    return s.done()


# ---- which parts matter? ------------------------------------------------------------------------
def components(t):
    s, h, x0, w = Svg(700, 536, t, "Effect left after corrupting each part"), 186, 44, 640
    # where to write a name: (side, dx, dy) from the dot
    place = {"mix0": ("start", 9, 4), "mlp10": ("end", -7, 12), "mix13": ("middle", 0, 34), "mlp15": ("start", 7, 12),
             "mlp16": ("end", -8, 6), "mlp22": ("start", 8, 12), "mlp31": ("end", -8, -4), "mix2": ("start", 8, -8)}
    for i, pair in enumerate(D.PAIRS):
        y0, left = 40 + i * 240, D.effect_left(pair)
        py, px = lambda v: y0 + h - (v + .08) / 1.3 * h, lambda n: x0 + 8 + (D.order(n) + .5) / 64 * (w - 16)
        s.text(x0, y0 - 14, NAMES[pair], pair, 14, bold=True)
        for k in range(0, 32, 2):
            s.rect(x0 + 8 + 2 * k / 64 * (w - 16), y0, (w - 16) / 32, h, "card", op=.55)
        for v in (0, .5, 1):
            s.line((x0, py(v)), (x0 + w, py(v)), colour="soft" if v == 1 else "grid", w=1.2 if v == 1 else 1)
            s.text(x0 - 7, py(v) + 4, num(v, 1), "mut", 11, "end")
        for k in range(0, 32, 2):
            s.text(x0 + 8 + (2 * k + 1) / 64 * (w - 16), y0 + h + 14, k, "mut", 10.5, "middle")
        named = {n for n in left if D.mean(left[n]) < .805 or D.mean(left[n]) > 1.09}
        for n, values in left.items():
            m, x = D.mean(values), px(n)
            s.line((x, py(min(values))), (x, py(max(values))), colour="mut", w=1, op=.7)
            tip = f"{n}: {m:.2f} left (from {min(values):.2f} to {max(values):.2f})"
            if n.startswith("mlp"):
                s.rect(x - 3.6, py(m) - 3.6, 7.2, 7.2, "ff", tip=tip)
            elif D.layer(n) in D.ATTENTION:
                s.dot(x, py(m), 5.2, "at", tip=tip)
            else:
                s.dot(x, py(m), 3.9, "bg", stroke="dn", sw=1.8, tip=tip)
            if n in named:
                side, dx, dy = place.get(n, ("start", 9, 4))
                s.text(x + dx, py(m) + dy, f"{n} {num(m)}", size=11.5, anchor=side, bold=True)
    s.text(x0 + w / 2, 497, "layer", "soft", 12, "middle")
    s.dot(56, 520, 5.2, "at")
    s.text(67, 524, "attention mixer", "soft", 12)
    s.dot(186, 520, 3.9, "bg", stroke="dn", sw=1.8)
    s.text(196, 524, "DeltaNet mixer", "soft", 12)
    s.rect(306, 516, 7.2, 7.2, "ff")
    s.text(319, 524, "MLP", "soft", 12)
    s.text(684, 524, "Thin lines: lowest to highest prompt", "mut", 11.5, "end")
    return s.done()


def compare(t):
    s, x0, y0, size, lo, hi = Svg(560, 470, t, "Each part's effect for both prompt types"), 62, 18, 390, .18, 1.14
    px, py = lambda v: x0 + (v - lo) / (hi - lo) * size, lambda v: y0 + size - (v - lo) / (hi - lo) * size
    for v in (.2, .4, .6, .8, 1):
        c = "soft" if v == 1 else "grid"
        s.line((px(v), y0), (px(v), y0 + size), colour=c)
        s.line((x0, py(v)), (x0 + size, py(v)), colour=c)
        s.text(px(v), y0 + size + 15, num(v, 1), "mut", 11, "middle")
        s.text(x0 - 7, py(v) + 4, num(v, 1), "mut", 11, "end")
    s.line((px(lo), py(lo)), (px(hi), py(hi)), colour="soft", dash="5 4")
    a, b = (D.effect_left(p) for p in D.PAIRS)
    place = {"mix19": (9, 4), "mix15": (9, 4), "mlp22": (-9, 4), "mlp16": (-9, 4), "mix13": (9, 12), "mix11": (9, 2),
             "mix30": (-9, -1), "mlp10": (0, 18)}
    for n in a:
        if n == "mix0":
            continue
        x, y, tip = px(D.mean(a[n])), py(D.mean(b[n])), f"{n}: refusal {D.mean(a[n]):.2f}, permission {D.mean(b[n]):.2f}"
        if n.startswith("mlp"):
            s.rect(x - 3.6, y - 3.6, 7.2, 7.2, "ff", tip=tip)
        elif D.layer(n) in D.ATTENTION:
            s.dot(x, y, 5.2, "at", tip=tip)
        else:
            s.dot(x, y, 3.9, "bg", stroke="dn", sw=1.8, tip=tip)
        if n in place:
            dx, dy = place[n]
            s.text(x + dx, y + dy, n, size=12, bold=True, anchor="start" if dx > 0 else "end" if dx else "middle")
    s.text(x0 + size / 2, y0 + size + 36, "effect left, refusal prompts", "refusal", 12.5, "middle", True)
    s.text(18, y0 + size / 2, "effect left, permission prompts", "permission", 12.5, "middle", True, -90)
    s.text(px(.27), py(.205), "matters for both", "mut", 11.5)
    for i, (c, words) in enumerate((("at", "attention"), ("dn", "DeltaNet"), ("ff", "MLP"))):
        y = 30 + i * 22
        if c == "ff":
            s.rect(468, y - 3.6, 7.2, 7.2, c)
        else:
            s.dot(472, y, 5.2 if c == "at" else 3.9, c if c == "at" else "bg", stroke=c, sw=1.8)
        s.text(484, y + 4, words, "soft", 12)
    return s.done()


# ---- is the circuit needed, and is it enough? -------------------------------------------------------
def cut(t, toward_su=False):
    s, h, w = Svg(700, 322, t, "Effect left after cutting our circuit or random edges"), 210, 278
    lo, hi = math.log(15), math.log(1000)
    for i, pair in enumerate(D.PAIRS):
        x0, y0, v = 46 + i * 350, 40, D.verify(pair, toward_su)
        px, py = lambda n: x0 + (math.log(n) - lo) / (hi - lo) * w, lambda e: y0 + h - (e + .06) / 1.1 * h
        s.text(x0, 24, NAMES[pair], pair, 14, bold=True)
        for e in (0, .25, .5, .75, 1):
            s.line((x0, py(e)), (x0 + w, py(e)), colour="grid")
            s.text(x0 - 7, py(e) + 4, num(e), "mut", 11, "end")
        for n in (20, 50, 100, 200, 400, 800):
            s.text(px(n), y0 + h + 15, n, "mut", 11, "middle")
        sizes = [(k, sum(e[0] != "emb" for e in c)) for k, c in v["circuits"].items()]
        sizes = [(k, n) for k, n in sizes if 0 < n < 1000]
        for j in range(3):
            s.line(*[(px(n), py(D.mean(v["random_cut"][k][j::3]))) for k, n in sizes], colour="random", w=1, op=.55)
        s.line(*[(px(n), py(D.mean(v["random_cut"][k]))) for k, n in sizes], colour="random", w=2.4)
        s.line(*[(px(n), py(D.mean(v["circuit_cut"][k]))) for k, n in sizes], colour=pair, w=2.6)
        for k, n in sizes:
            for column, colour in (("random_cut", "random"), ("circuit_cut", pair)):
                m = D.mean(v[column][k])
                a, b = D.interval(v[column][k])
                s.dot(px(n), py(m), 4, colour, stroke="bg", sw=1.2, tip=f"{n} edges cut: {m:.2f} left (95%: {a:.2f} to {b:.2f})")
        k, n = sizes[1]
        s.text(px(n) + 8, py(D.mean(v["random_cut"][k])) - 12, "random edges", "soft", 12)
        k, n = sizes[0]
        s.text(px(n) + 6, py(D.mean(v["circuit_cut"][k])) - 11, "our circuit", pair, 12, bold=True)
        s.text(x0 + w / 2, y0 + h + 34, "edges cut", "soft", 12, "middle")
    s.text(700 / 2, 312, "1 = the clean decision, 0 = like the corrupted prompt. Thin lines: the three random sets.", "mut", 11.5, "middle")
    return s.done()


def keep(t):
    s, x0, y0, w, h = Svg(700, 346, t, "Effect kept when only the circuit is left"), 46, 20, 500, 256
    px, py = lambda f: x0 + f * w, lambda e: y0 + h - (e + .15) / 1.2 * h
    for e in (0, .25, .5, .75, 1):
        s.line((x0, py(e)), (x0 + w, py(e)), colour="grid")
        s.text(x0 - 7, py(e) + 4, num(e), "mut", 11, "end")
    for f in (0, .25, .5, .75, 1):
        s.text(px(f), y0 + h + 16, f"{f:.0%}", "mut", 11, "middle")
    small = D.load("verify_refusal.json", D.CIRCUITS / "Qwen3.5-0.8B")
    lines = [(D.verify(p), "only_random", 2145, "random", "5 4", 1.6) for p in D.PAIRS]
    lines += [(small, "only_circuit", 1225, "mut", "2 3", 2)]
    lines += [(D.verify(p), "only_circuit", 2145, p, None, 2.8) for p in D.PAIRS]
    for v, column, total, colour, dash, width in lines:
        points = [(len(c) / total, D.mean(v[column][k]), len(c)) for k, c in v["circuits"].items() if c]
        s.line((px(0), py(0)), *[(px(f), py(e)) for f, e, _ in points], (px(1), py(1)), colour=colour, w=width, dash=dash)
        if not dash:
            for f, e, n in points:
                s.dot(px(f), py(e), 4, colour, stroke="bg", sw=1.2, tip=f"{n} of {total} edges: {e:.2f} kept")
    for i, (colour, dash, words) in enumerate(((D.PAIRS[1], None, "permission"), (D.PAIRS[0], None, "refusal"),
                                               ("mut", "2 3", "refusal, 0.8B model"), ("random", "5 4", "random circuits"))):
        s.line((556, 52 + i * 26), (578, 52 + i * 26), colour=colour, w=2.4, dash=dash)
        s.text(584, 56 + i * 26, words, "soft", 11.5)
    s.text(x0 + w / 2, y0 + h + 36, "share of all edges that stay intact", "soft", 12, "middle")
    s.text(x0 + w / 2, y0 + h + 56, "1 = the clean decision, 0 = like the corrupted prompt", "mut", 11.5, "middle")
    return s.done()


# ---- the circuits themselves ----------------------------------------------------------------------------
ROW, TOP, BOX_W, BOX_H = 31, 104, 90, 21
MIX_X, MLP_X, MID = 122, 300, 256                        # left edge of each lane, and the middle channel
CIRCUIT_W, CIRCUIT_H = 500, TOP + 32 * ROW + 120


def draw_circuit(s, pair, ox=0, folder=D.MODEL, edges=None, other=None, title=None, words=None, same="circuits"):
    """
    The real circuit: every box is a part of the model at its true layer, every arrow one edge. Without `edges`, the small
    circuit of the 4B that was tested, with the edges of the other prompt type in white.
    """
    t, S, left = s.t, D.scores(pair, folder), D.effect_left(pair, folder)
    if edges is None:
        edges, test = D.small_circuit(pair)
        other = set(D.small_circuit(D.PAIRS[1 - D.PAIRS.index(pair)])[0])
        words = (f"{len(edges)} edges. Cutting {test['cut']} of them leaves {test['circuit']:.2f} of the effect "
                 f"({test['random']:.2f} for random edges).")
    y = lambda n: TOP - 40 if n == "emb" else TOP + 32 * ROW + 16 if n == "out" else \
        TOP + D.layer(n) * ROW + (9 if n.startswith("mlp") else 0)
    s.text(ox + 26, 24, title or NAMES[pair], pair, 16, bold=True)
    s.text(ox + 26, 43, words, "soft", 12)
    depth = D.by_depth(pair, folder)

    # depth bands: how far to trust the arrows
    for k, (name, lo, hi) in enumerate(D.DEPTHS):
        a, b = TOP + lo * ROW - 13, TOP + min(hi, 32) * ROW - 13
        s.rect(ox + 44, a, 440, b - a - 3, "card", r=6, op=[.95, .55, .2][k])
        s.text(ox + 478, (a + b) / 2, f"EAP-IG accuracy here: {depth[k][1]:.2f}", "mut", 11.5, "middle", turn=90)
    for n in range(32):
        s.text(ox + 34, TOP + n * ROW + 8, n, "mut", 10.5, "end")
    s.text(ox + 34, TOP - 18, "layer", "mut", 10.5, "end")
    s.text(ox + MIX_X - 4, TOP - 20, "mixers", "mut", 11.5, "middle")
    s.text(ox + MLP_X + BOX_W / 2, TOP - 20, "MLPs", "mut", 11.5, "middle")

    def arrow(p0, p1, p2, p3, colour, w, dash, tip, op=1):
        """Cubic curve with its own arrow head, so the colour always matches."""
        dx, dy = p3[0] - p2[0], p3[1] - p2[1]
        d = math.hypot(dx, dy) or 1
        ux, uy, head = dx / d, dy / d, 5 + w * 1.15
        base = (p3[0] - ux * head, p3[1] - uy * head)
        s.path(f"M{p0[0]:.1f} {p0[1]:.1f}C{p1[0]:.1f} {p1[1]:.1f} {p2[0]:.1f} {p2[1]:.1f} {base[0]:.1f} {base[1]:.1f}",
               colour, w, dash, op, tip)
        half = 2.6 + w * .75
        s.add(f'<path d="M{p3[0]:.1f} {p3[1]:.1f}L{base[0] - uy * half:.1f} {base[1] + ux * half:.1f}'
              f'L{base[0] + uy * half:.1f} {base[1] - ux * half:.1f}Z" fill="{s.c(colour)}" fill-opacity="{op}"/>')

    lane = lambda n: "mix" if n.startswith("mix") else "mlp" if n.startswith("mlp") else n
    order = sorted(edges, key=lambda e: (e in other, abs(S[e])))
    for u, v in order:
        value, both = S[u, v], (u, v) in other
        w = 1.1 + 3.4 * min(1, abs(value) / 1.2)
        colour, dash = ("shared" if both else "edge"), ("4 3" if u == "emb" else None)
        tip = f"{u} → {v}: score {num(value)}" + (f", in both {same}" if both else "")
        yu, yv = y(u), y(v)
        if lane(u) == lane(v):                                         # same lane: down the side, further out if longer
            x, sign = (ox + MIX_X, -1) if lane(u) == "mix" else (ox + MLP_X + BOX_W, 1)
            span = D.layer(v) - D.layer(u)
            if span == 1:
                cx = x - sign * BOX_W / 2
                arrow((cx, yu + BOX_H / 2), (cx, yu + BOX_H / 2 + 2), (cx, yv - BOX_H / 2 - 4), (cx, yv - BOX_H / 2),
                      colour, w, dash, tip)
            else:
                out = x + sign * (13 + 15 * math.sqrt(span))
                arrow((x, yu + 4), (out, yu + 6), (out, yv - 6), (x + sign * 1, yv - 4), colour, w, dash, tip)
        elif u == "emb":
            if v == "mix0":
                cx = ox + MIX_X + BOX_W / 2
                arrow((ox + MID - 62, yu), (cx + 6, yu), (cx, yu + 6), (cx, yv - BOX_H / 2), colour, w, dash, tip)
            else:
                x = ox + MLP_X
                arrow((ox + MID + 4, yu + 11), (ox + MID + 4, yv - 14), (x - 26, yv - 3), (x, yv - 3), colour, w, dash, tip)
        elif v == "out":
            x = ox + (MIX_X + BOX_W if lane(u) == "mix" else MLP_X)
            to = ox + MID + (-12 if lane(u) == "mix" else 12)
            arrow((x, yu + 3), (to, yu + 6), (to, yv - 50), (to, yv - 11), colour, w, dash, tip)
        else:
            a, b = (ox + MIX_X + BOX_W, ox + MLP_X) if lane(u) == "mix" else (ox + MLP_X, ox + MIX_X + BOX_W)
            bend = (b - a) * .45
            arrow((a, yu + 3), (a + bend, yu + 3), (b - bend, yv - 3), (b, yv - 3), colour, w, dash, tip)

    nodes = {n for e in edges for n in e}
    for n in ("emb", "out"):
        if n in nodes:
            s.rect(ox + MID - 62, y(n) - 11, 124, 22, "bg", "soft", 1.3, 6)
            s.text(ox + MID, y(n) + 4.5, "emb: the prompt" if n == "emb" else "out: the next word", size=12, anchor="middle", bold=True)
    for n in sorted(nodes - {"emb", "out"}, key=D.order):
        m = D.mean(left[n])
        kind = "ff" if n.startswith("mlp") else "at" if D.layer(n) in D.ATTENTION else "dn"
        x, strength = ox + (MLP_X if kind == "ff" else MIX_X), max(0, min(1, (1 - m) / .8))
        s.rect(x, y(n) - BOX_H / 2, BOX_W, BOX_H, "bg", r=5)
        s.rect(x, y(n) - BOX_H / 2, BOX_W, BOX_H, kind, kind, 1.5, 5, op=.05 + .95 * strength,
               tip=f"{n}: corrupting it leaves {m:.2f} of the effect")
        ink = "#ffffff" if strength > .7 else "fg"
        s.text(x + 9, y(n) + 4.5, n, ink, 12.5, bold=True)
        s.text(x + BOX_W - 8, y(n) + 4.5, f"{m:.2f}", ink if strength > .5 else "soft", 11.5, "end")

    yy = TOP + 32 * ROW + 56
    x = ox + 44
    for kind, words, dx in (("at", "attention", 0), ("dn", "DeltaNet", 96), ("ff", "MLP", 188)):
        s.rect(x + dx, yy - 9, 12, 12, kind, kind, 1.3, 3, op=.3)
        s.text(x + dx + 18, yy + 1.5, words, "soft", 12)
    s.text(x + 250, yy + 1.5, "number: effect left without it", "soft", 12)
    for k, (colour, dash, words) in enumerate((("shared", None, f"in both {same}"), ("edge", None, "only in this one"),
                                               ("edge", "4 3", "the prompt's own, never cut"))):
        dx = (0, 136, 270)[k]
        s.line((x + dx, yy + 22), (x + dx + 20, yy + 22), colour=colour, w=2.6, dash=dash)
        s.text(x + dx + 26, yy + 26, words, "soft", 12)
    s.text(x, yy + 50, "Thicker arrow = larger score." + (f" The one from emb to mix0 is really {abs(S['emb', 'mix0']) / 1.2:.0f} times thicker."
                                                         if ("emb", "mix0") in edges and abs(S["emb", "mix0"]) > 1.8 else ""), "mut", 11.5)


def circuit(t, pair):
    s = Svg(CIRCUIT_W, CIRCUIT_H, t, f"The small circuit for {pair} prompts")
    draw_circuit(s, pair)
    return s.done()


# ---- the 4B next to the 9B --------------------------------------------------------------------
NINE = D.CIRCUITS / "Qwen3.5-9B"
MODELS = (("4B", D.MODEL, "random"), ("9B", NINE, "toward"))


def same_prompts(pair, name, folder):
    """Effect left without one part, on the six prompts that the 9B was tested with."""
    six = [g[:2] for g in D.load(f"components_{pair}.json", NINE)["prompts"]]
    c = D.load(f"components_{pair}.json", folder)
    return D.mean([x for g, x in zip(c["prompts"], c["effect_left"][name]) if g[:2] in six])


def head_left(pair, name, folder):
    return D.mean([r["left"][name] for r in D.load(f"heads_{pair}.json", folder)["test"] if r["left"]])


def two_models(t, label, panels, lo, hi, ticks, n, value, axis, h=170):
    """Two panels, one dot per model and position, hanging from the line at 1 (the cut did nothing)."""
    s, w = Svg(700, h + 92, t, label), 296
    py = lambda v: 34 + (hi - v) / (hi - lo) * h
    for k, (title, key) in enumerate(panels):
        x0 = 52 + k * 334
        s.text(x0, 20, title, size=13, bold=True)
        for v in ticks:
            s.line((x0, py(v)), (x0 + w, py(v)), colour="soft" if v == 1 else "grid")
            if k == 0:
                s.text(x0 - 8, py(v) + 4, f"{v:g}", "mut", 11, "end")
        for j, name in enumerate(n):
            mid = x0 + (j + .5) * w / len(n)
            for (model, folder, colour), dx in zip(MODELS, (-.17, .17)):
                x, v = mid + dx * w / len(n), value(key, name, folder)
                s.line((x, py(1)), (x, py(v)), colour=colour, w=2, op=.6)
                s.dot(x, py(v), 4.6, colour, tip=f"{model}, {title.split(',')[0]}, {name}: {num(v)}")
            s.text(mid, h + 50, name, "mut", 10.5, "middle")
    s.text(52, h + 80, axis, "soft", 12)
    for x, (model, _, colour) in zip((500, 600), MODELS):
        s.dot(x, h + 76, 4.8, colour)
        s.text(x + 10, h + 80, f"Qwen3.5-{model}", "soft", 12)
    return s.done()


def nine_circuit(pair):
    """
    The 9B's circuit, by the recipe of the 4B's small ones: grown backwards from the next word, only edges towards su and the
    prompt's own. Refusal: at most 25 edges, as in the 4B. Permission: the first size with a complete path from the prompt.
    """
    S = D.scores(pair, NINE)
    usable = {e: x for e, x in S.items() if x < 0 or e[0] == "emb"}
    for size in ([25] if pair == "refusal" else range(25, 200)):
        edges, _ = D.circuit_of(usable, size)
        if edges:
            return edges


def model_circuit(s, pair, nine, ox=0):
    """One model's circuit. White: the same edge is in the other model's circuit."""
    four, big = D.small_circuit(pair)[0], nine_circuit(pair)
    if not nine:
        test = D.small_circuit(pair)[1]
        return draw_circuit(s, pair, ox, D.MODEL, four, set(big), f"Qwen3.5-4B, {pair}",
                            f"{len(four)} edges. Cutting {test['cut']} of them leaves {test['circuit']:.2f} of the effect.", "models")
    v = D.load(f"verify_{pair}.json", NINE)                               # the smallest tested circuit that contains all of it
    size = next(k for k, c in v["circuits"].items() if set(big) <= {tuple(e) for e in c})
    draw_circuit(s, pair, ox, NINE, big, set(four), f"Qwen3.5-9B, {pair}",
                 f"{len(big)} edges, all part of a circuit of {len(v['circuits'][size])}. Cutting that one leaves {D.mean(v['circuit_cut'][size]):.2f}.", "models")


def one_model(t, pair, nine):
    s = Svg(CIRCUIT_W, CIRCUIT_H, t, f"The small {pair} circuit of Qwen3.5-{'9B' if nine else '4B'}")
    model_circuit(s, pair, nine)
    return s.done()


def two_circuits(t, pair):
    s = Svg(2 * CIRCUIT_W, CIRCUIT_H, t, f"The small {pair} circuits of Qwen3.5-4B and Qwen3.5-9B")
    for k in (0, 1):
        model_circuit(s, pair, k == 1, k * CIRCUIT_W)
    return s.done()


def two_models_layers(t):
    return two_models(t, "Effect left when a whole attention layer is corrupted, in the 4B and the 9B",
                      [("Permission", "permission"), ("Refusal", "refusal")], 0, 1.3, (0, .25, .5, .75, 1, 1.25), D.ATTENTION,
                      lambda pair, i, folder: same_prompts(pair, f"mix{i}", folder), "number of the attention layer")


def two_models_heads(t):
    return two_models(t, "Effect left when a single attention head is cut, permission prompts, in the 4B and the 9B",
                      [("mix15, permission", 15), ("mix19, permission", 19)], .7, 1.25, (.7, .8, .9, 1, 1.1, 1.2), range(16),
                      lambda i, h, folder: head_left("permission", f"mix{i} head {h}", folder), "number of the head")


FIGURES = {
    "two_circuits_permission": lambda t: two_circuits(t, "permission"), "two_circuits_refusal": lambda t: two_circuits(t, "refusal"),
    "two_models_layers": two_models_layers, "two_models_heads": two_models_heads,
    "agent": agent, "prompt_pairs": pairs, "edge_scores": matrix, "accuracy": accuracy, "accuracy_by_depth": depth,
    "components": components, "components_compared": compare, "cut": cut, "cut_toward_su": lambda t: cut(t, True), "keep": keep,
    "circuit_refusal": lambda t: circuit(t, "refusal"), "circuit_permission": lambda t: circuit(t, "permission"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = shutil.which("rsvg-convert")
    for name, draw in FIGURES.items():
        path = OUT / f"{name}.svg"
        path.write_text(draw(LIGHT))
        if pdf:
            subprocess.run([pdf, "-f", "pdf", "-o", str(path.with_suffix(".pdf")), str(path)], check=True)
    print(f"{len(FIGURES)} figures in {OUT}" + ("" if pdf else " (SVG only: rsvg-convert is not installed)"))


if __name__ == "__main__":
    main()
