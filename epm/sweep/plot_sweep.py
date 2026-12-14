#!/usr/bin/env python3
# University of Florida
# Author: Bohdan Purtell
# Course: EEL4930, Intro to HPC / GPU Computing, Lab 3
# Module: "plot_sweep.py"
# plots the sweep: median per_iter_ms vs CX, one line per block shape
#
# AI-ASSISTED: written with an AI coding assistant to make the sweep plot
# without matplotlib. Verified by checking the medians against results.csv.
#
# usage (from epm/):  python3 sweep/plot_sweep.py
# reads sweep/results.csv, writes sweep/sweep.svg and sweep/sweep_medians.csv
import csv
import math
import os
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
runs = defaultdict(list)
with open(os.path.join(HERE, "results.csv")) as f:
    for r in csv.DictReader(f):
        runs[(int(r["BX"]), int(r["BY"]), int(r["CX"]))].append(float(r["per_iter_ms"]))

cxs = sorted({k[2] for k in runs})
blocks = sorted({(k[0], k[1]) for k in runs}, key=lambda b: (b[0] * b[1], b[0]))
med = {k: statistics.median(v) for k, v in runs.items()}
best = min(med, key=med.get)

with open(os.path.join(HERE, "sweep_medians.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["block"] + [f"CX={c}" for c in cxs])
    for b in blocks:
        w.writerow([f"{b[0]}x{b[1]}"] + [f"{med[(b[0], b[1], c)]:.3f}" for c in cxs])

# Categorical slots 1-4 (blue, orange, aqua, yellow), fixed order; markers as secondary encoding.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["circle", "square", "diamond", "triangle"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

Wd, Ht = 760, 460
L, R, T, B = 70, 150, 56, 62
pw, ph = Wd - L - R, Ht - T - B
ymin, ymax = 10.0, 24.0
xs = {c: L + pw * i / (len(cxs) - 1) for i, c in enumerate(cxs)}   # log2 spacing: CX doubles each step
def ys(v): return T + ph * (1 - (v - ymin) / (ymax - ymin))

def marker(kind, x, y, color):
    s = 4.5
    ring = f'stroke="{SURFACE}" stroke-width="2"'
    if kind == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{s}" fill="{color}" {ring}/>'
    if kind == "square":
        return f'<rect x="{x-s:.1f}" y="{y-s:.1f}" width="{2*s}" height="{2*s}" rx="1" fill="{color}" {ring}/>'
    if kind == "diamond":
        d = s * 1.35
        return f'<path d="M{x:.1f},{y-d:.1f} L{x+d:.1f},{y:.1f} L{x:.1f},{y+d:.1f} L{x-d:.1f},{y:.1f} Z" fill="{color}" {ring}/>'
    d = s * 1.3
    return f'<path d="M{x:.1f},{y-d:.1f} L{x+d:.1f},{y+d*0.8:.1f} L{x-d:.1f},{y+d*0.8:.1f} Z" fill="{color}" {ring}/>'

o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wd}" height="{Ht}" viewBox="0 0 {Wd} {Ht}" '
     f'font-family="Helvetica, Arial, sans-serif" role="img" aria-labelledby="t d">',
     f'<rect width="{Wd}" height="{Ht}" fill="{SURFACE}"/>',
     f'<title id="t">EPM sweep: median time per compute() vs points per thread</title>',
     f'<desc id="d">NVIDIA L4, benchmark 2045x2047 grid, 4000 atoms, iters=20, median of 5 runs. '
     f'Best: {best[0]}x{best[1]} block, CX={best[2]}, {med[best]:.2f} ms.</desc>',
     f'<text x="{L}" y="24" font-size="16" font-weight="bold" fill="{TEXT}">'
     f'Time per map vs points per thread (CX), by block shape</text>',
     f'<text x="{L}" y="42" font-size="12" fill="{TEXT2}">NVIDIA L4 · 2045×2047 grid, 4000 atoms · '
     f'median of 5 runs, --iters 20 · lower is better</text>']
for v in range(int(ymin), int(ymax) + 1, 2):
    y = ys(v)
    o.append(f'<line x1="{L}" x2="{L+pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
    o.append(f'<text x="{L-8}" y="{y+4:.1f}" font-size="11" fill="{TEXT2}" text-anchor="end">{v}</text>')
for c, x in xs.items():
    o.append(f'<text x="{x:.1f}" y="{T+ph+18}" font-size="11" fill="{TEXT2}" text-anchor="middle">{c}</text>')
o.append(f'<text x="{L+pw/2:.1f}" y="{Ht-18}" font-size="12" fill="{TEXT}" text-anchor="middle">'
         f'Points per thread, CX (log₂ scale)</text>')
o.append(f'<text transform="translate(20,{T+ph/2:.1f}) rotate(-90)" font-size="12" fill="{TEXT}" '
         f'text-anchor="middle">Median per_iter_ms</text>')

for (b, color, mk) in zip(blocks, COLORS, MARKERS):
    pts = [(xs[c], ys(med[(b[0], b[1], c)])) for c in cxs]
    o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
             f'stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    for c, (x, y) in zip(cxs, pts):
        v = runs[(b[0], b[1], c)]
        o.append(f'<g>{marker(mk, x, y, color)}<title>{b[0]}x{b[1]}, CX={c}: median '
                 f'{med[(b[0], b[1], c)]:.3f} ms (runs {", ".join(f"{t:.2f}" for t in v)})</title></g>')

# Annotate the best point and the 512-thread register cliff at CX=32.
bx, by = xs[best[2]], ys(med[best])
o.append(f'<text x="{bx:.1f}" y="{by+24:.1f}" font-size="11" fill="{TEXT}" text-anchor="middle">'
         f'best {best[0]}×{best[1]}, CX={best[2]}: {med[best]:.2f} ms</text>')
worst32 = max(blocks, key=lambda b: med[(b[0], b[1], cxs[-1])])
wx, wy = xs[cxs[-1]], ys(med[(worst32[0], worst32[1], cxs[-1])])
o.append(f'<text x="{wx-10:.1f}" y="{wy-10:.1f}" font-size="11" fill="{TEXT}" text-anchor="end">'
         f'{worst32[0]}×{worst32[1]}: 80 regs/thread → 1 block/SM</text>')

# Legend (identity is never color-alone: marker shape + label).
lx, ly = L + pw + 24, T + 8
o.append(f'<text x="{lx}" y="{ly}" font-size="12" font-weight="bold" fill="{TEXT}">Block (BX×BY)</text>')
for n, (b, color, mk) in enumerate(zip(blocks, COLORS, MARKERS)):
    y = ly + 22 + n * 22
    o.append(f'<line x1="{lx}" x2="{lx+24}" y1="{y-4}" y2="{y-4}" stroke="{color}" stroke-width="2"/>')
    o.append(marker(mk, lx + 12, y - 4, color))
    o.append(f'<text x="{lx+32}" y="{y}" font-size="12" fill="{TEXT}">{b[0]}×{b[1]} ({b[0]*b[1]} thr)</text>')
o.append("</svg>")

with open(os.path.join(HERE, "sweep.svg"), "w") as f:
    f.write("\n".join(o))
print(f"best: {best[0]}x{best[1]} CX={best[2]} median {med[best]:.3f} ms")
