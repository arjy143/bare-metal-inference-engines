#!/usr/bin/env python3
"""Compare engine output JSON against reference JSON.
usage: compare.py ref.json out.json [tolerance]"""
import json
import math
import sys


def main():
    ref = json.load(open(sys.argv[1]))
    out = json.load(open(sys.argv[2]))
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    ok = True
    for key in ("logits", "mtp"):
        R, O = ref[key], out[key]
        if len(R) != len(O):
            print("%s: length mismatch %d vs %d" % (key, len(R), len(O)))
            ok = False
            continue
        worst = 0.0
        agree = 0
        for r, o in zip(R, O):
            scale = math.sqrt(sum(v * v for v in r) / len(r)) + 1e-9
            err = max(abs(a - b) for a, b in zip(r, o)) / scale
            worst = max(worst, err)
            agree += max(range(len(r)), key=lambda i: r[i]) == max(range(len(o)), key=lambda i: o[i])
        status = "OK" if worst <= tol else "FAIL"
        if worst > tol:
            ok = False
        print("%-6s rows %2d  max err/rms %.2e  argmax agree %d/%d  %s" % (key, len(R), worst, agree, len(R), status))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
