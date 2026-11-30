#!/usr/bin/env python3
"""CSV -> LaTeX table bodies and a text summary for the root-finding section.

  make_tables.py <results-dir>

Writes into <results-dir>:
  root_tab_conv_{wilkinson,chebyshev}.tex   iterations of the three implementations
                                            and forward error (replaces tab:conv-w-d / -c-d)
  root_tab_acc_{wilkinson,chebyshev}.tex    full accuracy table: forward error and
                                            normalized residual of cpu / mpc / fc
  root_tab_tts.tex                          time to solution of every case in which
                                            all three implementations converged
  root_tab_corner.tex                       per-iteration speedup at the four corners
  root_summary.md                           everything above in readable form
Only measured values are written; a missing measurement is printed as "--".
"""
import sys, os, math
from rootlib import load, group, best_cpu, acc_row, tex_num, IMPLS

d = sys.argv[1]
conv = group(load(os.path.join(d, "root_conv.csv")))
thr = group(load(os.path.join(d, "root_throughput.csv")))
sym = group(load(os.path.join(d, "root_conv_sym.csv")))
S = []                                    # summary lines
NS = sorted({k[2] for k in conv}) or [32, 64, 96, 128, 160, 192]
PS = sorted({k[3] for k in conv}) or [256, 512, 1024]
METHODS = [("aberth", "ABERTH"), ("sts", "STS")]

def it_str(r):
    if r is None:
        return "--"
    # '*': iteration limit reached; '+': stopped by the stagnation rule (not converged)
    if r["converged"]:
        return "%d" % r["iters"]
    return "%d%s" % (r["iters"], "+" if r["stop"] == "stall" else "*")

def get(g, m, prob, n, p, impl):
    rs = g.get((m, prob, n, p), {}).get(impl, [])
    return acc_row(rs)

# ---------------------------------------------------------------- conv tables
for prob in ("wilkinson", "chebyshev"):
    lines = []
    lines.append("% iterations of CPU / cu_mpc / cu_fcomplex and forward error of cu_fcomplex")
    lines.append("% (max_i |x_i - xi_i| against reference roots of the rounded-coefficient polynomial)")
    lines.append("% '*': criterion not met within the iteration limit; '+': stopped because max|correction| stagnated; '--': not available")
    lines.append("\\begin{tabular}{ll" + "rrrr" * len(PS) + "}\n\\hline")
    lines.append(" & " + "".join(" & \\multicolumn{4}{c}{%d bit}" % p for p in PS) + " \\\\")
    lines.append("algo & $n$" + " & it$_c$ & it$_m$ & it$_f$ & fwd.\\ err." * len(PS) + " \\\\ \\hline")
    for m, mname in METHODS:
        for i, n in enumerate(NS):
            cells = []
            for p in PS:
                rc, rm, rf = (get(conv, m, prob, n, p, x) for x in IMPLS)
                cells += [it_str(rc), it_str(rm), it_str(rf), tex_num(rf["fwd_err"]) if rf else "--"]
            head = ("\\multirow{%d}{*}{%s}" % (len(NS), mname)) if i == 0 else ""
            lines.append("%s & %d & %s \\\\" % (head, n, " & ".join(cells)))
        lines.append("\\hline")
    lines.append("\\end{tabular}")
    open(os.path.join(d, "root_tab_conv_%s.tex" % prob), "w").write("\n".join(lines) + "\n")

    lines = []
    lines.append("% forward error (fwd) and normalized residual max_i |p(x_i)| / sum_k |a_k||x_i|^(n-k) (nres)")
    lines.append("% of the three implementations; reference: rounded-coefficient polynomial")
    lines.append("\\begin{tabular}{llr rrr rrr rrr}\n\\hline")
    lines.append("algo & $n$ & bits & \\multicolumn{3}{c}{iterations} & \\multicolumn{3}{c}{forward error} & \\multicolumn{3}{c}{normalized residual} \\\\")
    lines.append(" & & & CPU & mpc & fc & CPU & mpc & fc & CPU & mpc & fc \\\\ \\hline")
    for m, mname in METHODS:
        for n in NS:
            for p in PS:
                rr = [get(conv, m, prob, n, p, x) for x in IMPLS]
                lines.append("%s & %d & %d & %s & %s & %s \\\\" % (
                    mname, n, p, " & ".join(it_str(r) for r in rr),
                    " & ".join(tex_num(r["fwd_err"]) if r else "--" for r in rr),
                    " & ".join(tex_num(r["norm_res"]) if r else "--" for r in rr)))
        lines.append("\\hline")
    lines.append("\\end{tabular}")
    open(os.path.join(d, "root_tab_acc_%s.tex" % prob), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- summary: conv
S.append("# Root-finding results: %s\n" % d)
S.append("## Convergence / accuracy (run to max|correction| < 2^-floor(0.75p))\n")
S.append("`it` = iterations (cpu/mpc/fc, `*` = limit reached, `+` = stopped by the stagnation rule, not converged); `fwd` = forward error vs reference roots of the "
         "rounded-coefficient polynomial; `nres` = normalized residual; `maxres` = max|p(x_i)| (cu_fcomplex).\n")
S.append("| problem | method | n | bits | log2(n!) | coeff inexact | it cpu/mpc/fc | fwd cpu | fwd mpc | fwd fc | nres cpu | nres mpc | nres fc | maxres fc | ref bits | ref ok |")
S.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for prob in ("wilkinson", "chebyshev"):
    for m, _ in METHODS:
        for n in NS:
            for p in PS:
                rr = [get(conv, m, prob, n, p, x) for x in IMPLS]
                r0 = next((r for r in rr if r), None)
                if r0 is None:
                    continue
                S.append("| %s | %s | %d | %d | %.0f | %d | %s | %s | %s | %s | %d | %d |" % (
                    prob, m, n, p, r0["log2_nfact"], r0["coeff_inexact"], "/".join(it_str(r) for r in rr),
                    " | ".join(tex_num(r["fwd_err"]) if r else "--" for r in rr),
                    " | ".join(tex_num(r["norm_res"]) if r else "--" for r in rr),
                    tex_num(rr[2]["max_res"]) if rr[2] else "--", r0["ref_prec"], r0["ref_ok"]))

# ---------------------------------------------------------------- time to solution
lines = ["% time to solution [s]: wall-clock time until the criterion is met (minimum of the repetitions),",
         "% CPU = fastest thread configuration; forward error attained in parentheses is given in the next columns",
         "\\begin{tabular}{llrr rrr rrr}\n\\toprule",
         "problem & method & $n$ & bits & CPU & \\texttt{cu\\_mpc} & \\texttt{cu\\_fcomplex} & "
         "\\multicolumn{3}{c}{forward error (CPU / mpc / fc)} \\\\\n\\midrule"]
S.append("\n## Time to solution [s] (all three implementations converged)\n")
S.append("| problem | method | n | bits | CPU best [s] | CPU cfg | it | cu_mpc [s] | it | cu_fc [s] | it | fwd cpu | fwd mpc | fwd fc | CPU/fc | CPU/mpc |")
S.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for prob in ("wilkinson", "chebyshev"):
    for m, mname in METHODS:
        for n in NS:
            for p in PS:
                impls = conv.get((m, prob, n, p), {})
                if not all(impls.get(x) for x in IMPLS):
                    continue
                bc = best_cpu(impls["cpu"], "time_ms_min")
                rm, rf = impls["mpc"][0], impls["fc"][0]
                ac = acc_row(impls["cpu"])
                if not (bc["converged"] and rm["converged"] and rf["converged"]):
                    continue
                lines.append("%s & %s & %d & %d & %.3f & %.3f & %.3f & %s & %s & %s \\\\" % (
                    prob.capitalize(), mname, n, p, bc["time_ms_min"] / 1e3, rm["time_ms_min"] / 1e3,
                    rf["time_ms_min"] / 1e3, tex_num(ac["fwd_err"]), tex_num(rm["fwd_err"]), tex_num(rf["fwd_err"])))
                S.append("| %s | %s | %d | %d | %.4f | %s | %d | %.4f | %d | %.4f | %d | %s | %s | %s | %.2f | %.2f |" % (
                    prob, m, n, p, bc["time_ms_min"] / 1e3, bc["cpucfg"], bc["iters"], rm["time_ms_min"] / 1e3,
                    rm["iters"], rf["time_ms_min"] / 1e3, rf["iters"], tex_num(ac["fwd_err"]),
                    tex_num(rm["fwd_err"]), tex_num(rf["fwd_err"]),
                    bc["time_ms_min"] / rf["time_ms_min"], bc["time_ms_min"] / rm["time_ms_min"]))
lines.append("\\bottomrule\n\\end{tabular}")
open(os.path.join(d, "root_tab_tts.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- throughput
S.append("\n## Throughput: time per iteration [ms] (fixed iteration count, minimum of the repetitions)\n")
S.append("CPU = fastest thread configuration for the case; speedup = CPU / GPU.\n")
S.append("| problem | method | n | bits | CPU best | CPU cfg | " +
         "all CPU cfgs (ms/it) | cu_mpc | cu_fc | speedup mpc | speedup fc |")
S.append("|---|---|---|---|---|---|---|---|---|---|---|")
cfg_wins = {}
corner = {}
for case in sorted(thr):
    m, prob, n, p = case
    impls = thr[case]
    if not impls.get("cpu"):
        continue
    bc = best_cpu(impls["cpu"], "ms_per_iter_min")
    cfg_wins[bc["cpucfg"]] = cfg_wins.get(bc["cpucfg"], 0) + 1
    allc = "; ".join("%s %.3f" % (r["cpucfg"], r["ms_per_iter_min"]) for r in impls["cpu"])
    rm = impls["mpc"][0] if impls.get("mpc") else None
    rf = impls["fc"][0] if impls.get("fc") else None
    sm = bc["ms_per_iter_min"] / rm["ms_per_iter_min"] if rm else float("nan")
    sf = bc["ms_per_iter_min"] / rf["ms_per_iter_min"] if rf else float("nan")
    corner[case] = (sm, sf)
    S.append("| %s | %s | %d | %d | %.3f | %s | %s | %s | %s | %.2f | %.2f |" % (
        prob, m, n, p, bc["ms_per_iter_min"], bc["cpucfg"], allc,
        "%.3f" % rm["ms_per_iter_min"] if rm else "--", "%.3f" % rf["ms_per_iter_min"] if rf else "--", sm, sf))
S.append("\nFastest CPU configuration, number of cases: " + ", ".join("%s: %d" % kv for kv in sorted(cfg_wins.items())))

lines = ["% per-iteration speedup over the fastest CPU configuration at the four corners (n, bits)",
         "\\begin{tabular}{lll rrrr}\n\\toprule",
         "method & problem & GPU & (32,128) & (192,128) & (32,1024) & (192,1024) \\\\\n\\midrule"]
for m, mname in METHODS:
    for prob in ("wilkinson", "chebyshev"):
        for j, g in enumerate(("mpc", "fc")):
            cells = []
            for (n, p) in ((32, 128), (192, 128), (32, 1024), (192, 1024)):
                c = corner.get((m, prob, n, p))
                cells.append("%.2f" % c[j] if c and not math.isnan(c[j]) else "--")
            lines.append("%s & %s & \\texttt{cu\\_%s} & %s \\\\" % (
                mname, prob.capitalize(), "mpc" if g == "mpc" else "fcomplex", " & ".join(cells)))
lines.append("\\bottomrule\n\\end{tabular}")
open(os.path.join(d, "root_tab_corner.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- symmetric initial values
if sym:
    S.append("\n## Sensitivity to the initial values: iterations with the conjugate-symmetric circle "
             "(angles 2pi(i+1/2)/n, as in the submitted version)\n")
    S.append("| problem | method | n | bits | it cpu/mpc/fc (symmetric) | it cpu/mpc/fc (asymmetric, main runs) |")
    S.append("|---|---|---|---|---|---|")
    for case in sorted(sym):
        m, prob, n, p = case
        a = [get(sym, m, prob, n, p, x) for x in IMPLS]
        b = [get(conv, m, prob, n, p, x) for x in IMPLS]
        S.append("| %s | %s | %d | %d | %s | %s |" % (prob, m, n, p, "/".join(it_str(r) for r in a),
                                                     "/".join(it_str(r) for r in b)))

open(os.path.join(d, "root_summary.md"), "w").write("\n".join(S) + "\n")
print("tables written to", d)
