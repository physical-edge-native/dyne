"""Print the functions of a WebAssembly module, to compare builds of the same solver across operating systems
(issue #524). For each function body in the code section: its index, its size, and the first 12 hex digits of its
SHA-256; then a digest of the sorted body hashes, which is the same for two builds whose functions differ only in
order. Also the section sizes. Standard library only.

    python3 scripts/wasm_functions.py <module.wasm> [--bodies]

Written by an AI assistant (Claude Code), 2026-12-25.
"""
import hashlib
import sys

NAMES = {0: 'custom', 1: 'type', 2: 'import', 3: 'function', 4: 'table', 5: 'memory', 6: 'global', 7: 'export',
         8: 'start', 9: 'element', 10: 'code', 11: 'data', 12: 'datacount'}


def uleb(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7f) << s
        s += 7
        if x < 0x80:
            return r, i


def main():
    path = sys.argv[1]
    b = open(path, 'rb').read()
    assert b[:4] == b'\0asm', 'not a wasm module'
    i = 8
    bodies = []
    sections = []
    while i < len(b):
        sid = b[i]
        size, j = uleb(b, i + 1)
        end = j + size
        name = NAMES.get(sid, str(sid))
        if sid == 0:
            n, k = uleb(b, j)
            name = 'custom:' + b[k:k + n].decode('utf-8', 'replace')
        sections.append((name, size, hashlib.sha256(b[j:end]).hexdigest()[:12]))
        if sid == 10:
            count, k = uleb(b, j)
            for _ in range(count):
                bs, k2 = uleb(b, k)
                bodies.append(b[k2:k2 + bs])
                k = k2 + bs
        i = end
    for name, size, h in sections:
        print(f'section {name}: {size} bytes, sha256 {h}')
    hs = [hashlib.sha256(x).hexdigest()[:12] for x in bodies]
    print(f'functions: {len(bodies)}, sorted-body digest {hashlib.sha256("".join(sorted(hs)).encode()).hexdigest()[:16]}')
    if '--bodies' in sys.argv:
        for n, (x, h) in enumerate(zip(bodies, hs)):
            print(f'  body {n}: {len(x)} bytes, {h}')


if __name__ == '__main__':
    main()
