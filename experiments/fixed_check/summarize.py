#!/usr/bin/env python3
"""Summarize fixed_ulp.csv: arithmetic mismatches and, per function, the number of
inputs, results that are not correctly rounded, results with error >= 1 ulp, max ulp."""
import sys, csv, collections
ar = collections.defaultdict(lambda: [0, 0, set()])
fn = collections.OrderedDict()
for r in csv.reader(open(sys.argv[1])):
    if r[1] == "arith":
        k = (r[2], r[3]); a = ar[k]
        a[0] += 3 * int(r[5]); a[1] += int(r[6]) + int(r[7]) + int(r[8]); a[2].add(int(r[4]))
    elif r[1] == "func":
        k = (r[2], r[3]); d = fn.setdefault(k, {})
        d[int(r[4])] = (int(r[6]), int(r[7]), int(r[8]), float(r[9]))
print("== +,-,* on the device vs MPFR RNDN / MPC RNDNN (operation results, mismatches)")
for (typ, inp), a in sorted(ar.items()):
    print(f"  {typ:9s} {inp:7s} PB={sorted(a[2])}: {a[0]} results, {a[1]} mismatches")
print("== functions: per precision  in-domain inputs / not correctly rounded / error>=1ulp / max ulp")
tot = collections.defaultdict(lambda: [0, 0, 0, 0.0])
for (f, cls), d in fn.items():
    s = "  ".join(f"{pb}: {v[0]}/{v[1]}/{v[2]}/{v[3]:.3g}" for pb, v in sorted(d.items()))
    print(f"  {f:6s} {cls:7s} {s}")
    for pb, v in d.items():
        t = tot[f]; t[0] += v[0]; t[1] += v[1]; t[2] += v[2]; t[3] = max(t[3], v[3])
print("== per function, all classes and precisions: inputs / not CR / >=1ulp / max ulp")
for f, t in tot.items():
    print(f"  {f:6s} {t[0]:9d} {t[1]:8d} {t[2]:8d} {t[3]:.6g}")
