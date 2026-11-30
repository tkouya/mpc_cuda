#!/usr/bin/env python3
"""regs_parse.py LIB ARCH PTXAS_LOG SASS_FILE  ->  CSV rows on stdout.

Combines, per kernel (entry function):
  * `nvcc -Xptxas -v` : registers per thread, stack frame, cumulative stack
    size, bytes of spill stores / loads
  * `cuobjdump -sass` : number of SASS instructions (16 bytes each on
    sm_90/sm_121) and how many of them read/write thread-local memory
    (LDL* = load local, STL* = store local).
"""
import re, sys
lib, arch, logf, sassf = sys.argv[1:5]
K2BITS = {3: 128, 5: 256, 10: 512, 20: 1024, 39: 2048, 78: 4096, 155: 8192}

def bits_of(fn):
    m = re.search(r'ILi(\d+)E', fn)
    if not m:
        return 'runtime'
    v = int(m.group(1))
    return str(K2BITS.get(v, v)) if lib == 'CAMPARY' else str(v)

def kname(fn):
    m = re.match(r'_Z(\d+)', fn)
    if not m: return fn
    n = int(m.group(1)); s = m.end()
    return fn[s:s + n]

props = {}; cur = None
for line in open(logf, errors='replace'):
    m = re.search(r"Function properties for (\S+)", line)
    if m: cur = m.group(1); props[cur] = {}; continue
    if cur is None: continue
    m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
    if m: props[cur].update(frame=m.group(1), sst=m.group(2), sld=m.group(3)); continue
    m = re.search(r"Used (\d+) registers", line)
    if m:
        props[cur]['regs'] = m.group(1)
        c = re.search(r"(\d+) bytes cumulative stack size", line)
        # no cumulative size is reported when the kernel calls separately
        # compiled (-dc) functions, as the cu_mpfr kernels do
        props[cur]['cum'] = c.group(1) if c else 'n/a'
        cur = None

sass = {}; cur = None
ins = re.compile(r'/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)')
for line in open(sassf, errors='replace'):
    m = re.search(r'Function : (\S+)', line)
    if m: cur = m.group(1); sass[cur] = [0, 0, 0]; continue
    if cur is None: continue
    m = ins.search(line)
    if m:
        op = m.group(1)
        sass[cur][0] += 1
        if op.startswith('LDL'): sass[cur][1] += 1
        if op.startswith('STL'): sass[cur][2] += 1

for fn, p in props.items():
    if 'regs' not in p: continue
    n, ldl, stl = sass.get(fn, ['', '', ''])
    code = n * 16 if n != '' else ''
    print(','.join(map(str, [lib, kname(fn), bits_of(fn), arch, p['regs'],
          p.get('frame', ''), p['cum'], p.get('sst', ''), p.get('sld', ''),
          n, code, ldl, stl])))
