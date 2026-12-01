#!/usr/bin/env python3
"""Figures for the root-finding section (replace Figs. 3-6 and the thread figure).

  make_figs.py [results-root] [out-dir]

results-root (default ../../results) contains one directory per machine
(gb10, h100) with root_throughput.csv; a machine without data is skipped.
Speedup = (time per iteration of the fastest CPU thread configuration)
        / (time per iteration on the GPU), fixed iteration count.

Output (out-dir, default ../../figs):
  root_speedup.pdf          2 x 4 panels, for a two-column-wide figure
  root_speedup_aberth.pdf   2 x 2 panels (Ehrlich-Aberth)
  root_speedup_sts.pdf      2 x 2 panels (STS)
  root_threads.pdf          Ehrlich-Aberth at 256 bits against every CPU configuration
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from rootlib import load, group, best_cpu

here = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "results")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "..", "figs")
os.makedirs(out, exist_ok=True)

MACH = [("gb10", "GB10"), ("h100", "H100")]
data = {}
for m, _ in MACH:
    g = group(load(os.path.join(root, m, "root_throughput.csv")))
    if g:
        data[m] = g
if not data:
    sys.exit("no root_throughput.csv found under " + root)

plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 11,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
                     "pdf.fonttype": 42, "lines.linewidth": 1.6, "lines.markersize": 5.5})
COL = {"fc": "#0072B2", "mpc": "#D55E00"}          # colour  = layer
LAB = {"fc": "cu_fcomplex", "mpc": "cu_mpc"}
LS = ["-", "--"]                                   # style   = fixed parameter (low, high)
MFILL = {"gb10": "none", "h100": None}             # marker  = machine (open: GB10, filled: H100)
MARK = {"gb10": "o", "h100": "s"}
PROB = [("wilkinson", "Wilkinson"), ("chebyshev", "Chebyshev nodes")]
METH = [("aberth", "Ehrlich\u2013Aberth"), ("sts", "STS")]
DEG = [32, 64, 96, 128, 160, 192]
PRC = [128, 256, 512, 1024]

def speedup(g, case, impl):
    impls = g.get(case, {})
    if not impls.get("cpu") or not impls.get(impl):
        return None
    return best_cpu(impls["cpu"], "ms_per_iter_min")["ms_per_iter_min"] / impls[impl][0]["ms_per_iter_min"]

def panel(ax, meth, prob, kind):
    """kind = 'deg': x = degree at 128 / 1024 bits;  'prec': x = precision at n = 32 / 192"""
    fixed = [128, 1024] if kind == "deg" else [32, 192]
    xs = DEG if kind == "deg" else PRC
    for mach in data:
        for impl in ("fc", "mpc"):
            for j, f in enumerate(fixed):
                pts = []
                for x in xs:
                    case = (meth, prob, x, f) if kind == "deg" else (meth, prob, f, x)
                    s = speedup(data[mach], case, impl)
                    if s is not None:
                        pts.append((x, s))
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[impl], linestyle=LS[j],
                            marker=MARK[mach], markerfacecolor=MFILL[mach] if MFILL[mach] else COL[impl])
    ax.axhline(1.0, color="0.35", linewidth=0.9)
    ax.set_yscale("log")
    ax.grid(True, which="major", color="0.85", linewidth=0.6)
    if kind == "deg":
        ax.set_xticks(DEG); ax.set_xlabel("degree $n$")
    else:
        ax.set_xscale("log", base=2); ax.set_xticks(PRC); ax.set_xticklabels([str(p) for p in PRC])
        ax.minorticks_off(); ax.set_yscale("log"); ax.set_xlabel("precision [bits]")

def legend(fig, ncol, y):
    h = [Line2D([], [], color=COL["fc"], label=LAB["fc"]), Line2D([], [], color=COL["mpc"], label=LAB["mpc"]),
         Line2D([], [], color="k", linestyle=LS[0], label="128 bits / $n=32$"),
         Line2D([], [], color="k", linestyle=LS[1], label="1024 bits / $n=192$")]
    for m, name in MACH:
        if m in data:
            h.append(Line2D([], [], color="k", linestyle="none", marker=MARK[m],
                            markerfacecolor=MFILL[m] if MFILL[m] else "k", label=name))
    fig.legend(handles=h, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))

# ---- one wide figure: rows = method, columns = (problem, sweep) -------------------------------
fig, axs = plt.subplots(2, 4, figsize=(13.0, 5.6), sharey="row")
for r, (meth, mname) in enumerate(METH):
    c = 0
    for prob, pname in PROB:
        for kind in ("deg", "prec"):
            ax = axs[r][c]; panel(ax, meth, prob, kind)
            ax.set_title("%s, %s" % (mname, pname))
            if c == 0:
                ax.set_ylabel("speedup per iteration\n(fastest CPU config. / GPU)")
            c += 1
legend(fig, 6, 1.0)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(out, "root_speedup.pdf")); plt.close(fig)

# ---- one figure per method: rows = problem, columns = sweep -----------------------------------
for meth, mname in METH:
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), sharey=True)
    for r, (prob, pname) in enumerate(PROB):
        for c, kind in enumerate(("deg", "prec")):
            ax = axs[r][c]; panel(ax, meth, prob, kind); ax.set_title(pname)
            if c == 0:
                ax.set_ylabel("speedup per iteration")
    legend(fig, 3, 1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(os.path.join(out, "root_speedup_%s.pdf" % meth)); plt.close(fig)

# ---- CPU thread configurations: Ehrlich-Aberth at 256 bits ------------------------------------
machs = [m for m, _ in MACH if m in data]
fig, axs = plt.subplots(1, len(machs), figsize=(4.6 * len(machs), 4.6), squeeze=False)
cyc = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
for i, mach in enumerate(machs):
    ax = axs[0][i]; g = data[mach]
    cfgs = []
    for case, impls in g.items():
        for r in impls.get("cpu", []):
            if r["cpucfg"] not in cfgs:
                cfgs.append(r["cpucfg"])
    for k, cfg in enumerate(cfgs):
        for impl, ls in (("fc", "-"), ("mpc", "--")):
            pts = []
            for n in DEG:
                impls = g.get(("aberth", "wilkinson", n, 256), {})
                cpu = [r for r in impls.get("cpu", []) if r["cpucfg"] == cfg]
                if cpu and impls.get(impl):
                    pts.append((n, cpu[0]["ms_per_iter_min"] / impls[impl][0]["ms_per_iter_min"]))
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=cyc[k % len(cyc)], linestyle=ls,
                        marker="o", markersize=4, label=("CPU: " + cfg.replace("_", " ")) if impl == "fc" else None)
    ax.axhline(1.0, color="0.35", linewidth=0.9)
    ax.set_yscale("log"); ax.set_xticks(DEG); ax.set_xlabel("degree $n$")
    ax.set_title(dict(MACH)[mach] + ": Ehrlich\u2013Aberth, Wilkinson, 256 bits")
    ax.grid(True, which="major", color="0.85", linewidth=0.6)
    # colours: CPU configuration; solid: cu_fcomplex, dashed: cu_mpc (stated in the caption)
    ax.tick_params(labelsize=10)
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    if i == 0:
        ax.set_ylabel("speedup per iteration")
fig.tight_layout()
fig.savefig(os.path.join(out, "root_threads.pdf"), bbox_inches="tight"); plt.close(fig)
print("figures written to", out)
