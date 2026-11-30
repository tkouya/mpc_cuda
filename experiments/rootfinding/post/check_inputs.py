#!/usr/bin/env python3
"""Verify that, in every case, all implementations read back the same
coefficients and the same initial values (hash of sign/exponent/limbs)."""
import sys, os
from rootlib import load, group

d = sys.argv[1]
bad = total = 0
for name in ("root_throughput.csv", "root_conv.csv", "root_conv_sym.csv"):
    for case, impls in group(load(os.path.join(d, name))).items():
        total += 1
        hs = {(r["coeff_hash"], r["init_hash"], r["init"]) for rs in impls.values() for r in rs}
        inits = {h[2] for h in hs}
        if len(hs) != len(inits):
            bad += 1
            print("INPUT MISMATCH", name, case, hs)
print("input check: %d cases, %d with differing coefficient/initial-value bits" % (total, bad))
sys.exit(1 if bad else 0)
