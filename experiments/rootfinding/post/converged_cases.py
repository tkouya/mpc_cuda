#!/usr/bin/env python3
"""List 'method problem n prec' of the cases in which cpu, mpc and fc all converged."""
import sys
from rootlib import load, group, IMPLS
for (m, prob, n, p), impls in sorted(group(load(sys.argv[1])).items()):
    if all(impls.get(x) and any(r["converged"] for r in impls[x]) for x in IMPLS):
        print(m, prob, n, p)
