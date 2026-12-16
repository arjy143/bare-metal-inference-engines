#!/usr/bin/env python3
"""Cross-check the C tokenizer against an independent Python byte-level BPE
built directly from tokenizer.json (ASCII texts; the pre-tokenizer regex is
translated to an ASCII-equivalent Python `re` pattern).
usage: tok_test.py tokenizer.json tokenizer.tok"""
import json, re, subprocess, sys

PAT = re.compile(r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")

def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))

def main():
    tj = json.load(open(sys.argv[1]))
    vocab = tj["model"]["vocab"]
    ranks = {}
    for i, m in enumerate(tj["model"]["merges"]):
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        ranks[(a, b)] = i
    b2u = bytes_to_unicode()
    specials = {a["content"]: a["id"] for a in tj["added_tokens"]}

    def bpe(piece):
        sym = [b2u[b] for b in piece.encode("utf-8")]
        while len(sym) > 1:
            best = min(range(len(sym) - 1), key=lambda i: ranks.get((sym[i], sym[i + 1]), 1 << 30))
            if (sym[best], sym[best + 1]) not in ranks:
                break
            sym = sym[:best] + [sym[best] + sym[best + 1]] + sym[best + 2:]
        return [vocab[s] for s in sym]

    def encode(text):
        out = []
        parts = re.split("(" + "|".join(re.escape(s) for s in sorted(specials, key=len, reverse=True)) + ")", text)
        for p in parts:
            if p in specials:
                out.append(specials[p])
            elif p:
                for m in PAT.finditer(p):
                    out += bpe(m.group(0))
        return out

    texts = [
        "Hello, world!", "The quick brown fox jumps over the lazy dog.",
        "I'm sure they'll say it's fine, isn't it? We've DONE it. You'D think so.",
        "    indented code\n\tdef f(x):\n        return x**2  # comment\n\n\n",
        "Numbers: 1234567890, 3.14159, -42, 1e-9, 0xFF",
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "a  b   c    d\r\n\r\ne\n \n  \n",
        "Symbols!!! ??? ... --- === +++ @@@ ### $$$ %%% ^^^ &&& *** ((( )))",
        "https://example.com/path?query=1&x=2#frag",
        "trailing spaces   ", "  leading", "\n\nnewlines\n", "MiXeD CaSe WoRdS 'S 'T",
        "for (int i = 0; i < n; i++) { sum += a[i] * b[i]; }",
    ]
    fails = 0
    for t in texts:
        exp = encode(t)
        got = subprocess.run(["./ik", "tokenize", "--tok", sys.argv[2], "-p", "-"], input=t.encode(),
                             capture_output=True).stdout.decode().split()
        got = [int(x) for x in got]
        ok = got == exp
        fails += not ok
        print(("OK  " if ok else "FAIL"), repr(t)[:60], "" if ok else "\n   exp %s\n   got %s" % (exp, got))
    print("tokenizer:", "ALL OK" if not fails else "%d FAILED" % fails)
    sys.exit(1 if fails else 0)

main()
