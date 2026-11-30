"""Shared helpers for the root-finding post-processing scripts."""
import csv, os, math
from collections import defaultdict

IMPLS = ("cpu", "mpc", "fc")

def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n", "prec", "iters", "converged", "reps", "iter_limit", "matched", "ref_ok",
                  "cpu_threads", "stall", "coeff_inexact", "ref_prec", "ref_exact"):
            r[k] = int(r[k])
        for k in ("time_ms_mean", "time_ms_min", "time_ms_max", "time_ms_sd", "ms_per_iter_min",
                  "final_delta", "log2_nfact"):
            r[k] = float(r[k])
    return rows

def key(r):
    return (r["method"], r["problem"], r["n"], r["prec"])

def group(rows):
    """{case: {impl: [rows]}}  (several cpu rows: one per thread configuration)"""
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g[key(r)][r["impl"]].append(r)
    return g

def best_cpu(rs, field):
    """fastest CPU thread configuration for this case"""
    return min(rs, key=lambda r: r[field]) if rs else None

def acc_row(rs):
    """the row that carries the accuracy metrics (the run made with the reference)"""
    for r in rs:
        if r["fwd_err"] != "nan" or r["norm_res"] != "nan":
            return r
    return rs[0] if rs else None

def tex_num(s):
    """'7.264e+173' -> 7.3e+173 (two significant digits, as in the paper's tables)"""
    if s in ("nan", "inf", "", None):
        return "--" if s != "inf" else "inf"
    m, e = s.lower().split("e")
    x = float(m); e = int(e)
    x = round(x, 1)
    if x >= 10.0:
        x /= 10.0; e += 1
    return "%.1fe%+d" % (x, e)

def fnum(s):
    """decimal string with a possibly huge exponent -> log10 value (float), or None"""
    if s in ("nan", "inf", "", None):
        return None
    m, e = s.lower().split("e")
    if float(m) == 0.0:
        return -math.inf
    return math.log10(float(m)) + int(e)
