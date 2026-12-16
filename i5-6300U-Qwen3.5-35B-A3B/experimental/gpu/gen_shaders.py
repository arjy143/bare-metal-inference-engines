#!/usr/bin/env python3
"""Generate the IK GPU compute kernels as SPIR-V and write src/gpu_shaders.h.

matvec_q4_nyN: y[j][row] = dot(W[row], x[j]) for Q4 rows (row header + 136-byte
super-blocks, see quant.h) and N float activation columns.
  * workgroup = 32 invocations handling R consecutive rows;
  * invocation g handles 64-weight groups g, g+32, ... of all R rows, so each
    activation value loaded is reused R times from registers;
  * per-group float partials, then a shared-memory reduction over the 32 lanes.
Bindings: 0 W (uint[]), 1 X (vec4[] = [ny][cols]), 2 G (float[] = [ny][cols/64],
sum of activations per 64-group), 3 Y (float[] = [ny][ystride]).
Push constants: rows, cols, ny, woff (words), rowwords, ystride, ybase.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from spirv import Module  # noqa: E402

R = 8      # rows per workgroup
LANES = 32


def matvec_q4(NY):
    m = Module()
    u, f = m.uint(), m.float()
    v4, v3u = m.vec(f, 4), m.vec(u, 3)
    W = m.ssbo(u, 4, 0, "W", readonly=True)
    X = m.ssbo(v4, 16, 1, "X", readonly=True)
    G = m.ssbo(f, 4, 2, "G", readonly=True)
    Y = m.ssbo(f, 4, 3, "Y")
    pc_t = m.struct([u] * 7, "PC", offsets=[0, 4, 8, 12, 16, 20, 24])
    PC = m.var("PushConstant", m.ptr("PushConstant", pc_t))
    lid = m.builtin("LocalInvocationId", v3u)
    wid = m.builtin("WorkgroupId", v3u)
    K = R * NY
    red = m.var("Workgroup", m.ptr("Workgroup", m.array(f, LANES * K)))
    p_u = m.ptr("StorageBuffer", u)
    p_v4 = m.ptr("StorageBuffer", v4)
    p_f = m.ptr("StorageBuffer", f)
    p_pc = m.ptr("PushConstant", u)
    p_wf = m.ptr("Workgroup", f)
    c = m.cu

    def ldW(idx):
        return m.load(u, m.chain(p_u, W, c(0), idx))

    def body():
        rows, cols, _ny, woff, rowwords, ystride, ybase = [m.load(u, m.chain(p_pc, PC, c(k))) for k in range(7)]
        lane = m.op("CompositeExtract", u, m.load(v3u, lid), 0)
        wg = m.op("CompositeExtract", u, m.load(v3u, wid), 0)
        row0 = m.imul(wg, c(R))
        ngroups = m.shr(cols, c(6))
        cols4 = m.shr(cols, c(2))
        last = m.op("ISub", u, rows, c(1))
        rb, d, dm = [], [], []
        for r in range(R):
            rr = m.umin(m.iadd(row0, c(r)), last)
            base = m.iadd(woff, m.imul(rr, rowwords))
            rb.append(base)
            d.append(m.bitcast_f(ldW(base)))
            dm.append(m.bitcast_f(ldW(m.iadd(base, c(1)))))
        acc = [m.fvar(f) for _ in range(K)]
        for a in acc:
            m.store(a, m.cf(0.0))
        gv = m.fvar(u)
        m.store(gv, lane)

        def group_body():
            g = m.load(u, gv)
            sb = m.shr(g, c(2))
            sub = m.band(g, c(3))
            xb4 = m.iadd(m.imul(sb, c(64)), m.imul(sub, c(16)))
            gs = [m.load(f, m.chain(p_f, G, c(0), m.iadd(m.imul(c(j), ngroups), g))) for j in range(NY)]
            sh = m.imul(sub, c(8))
            sc, mn, qb = [], [], []
            for r in range(R):
                blk = m.iadd(m.iadd(rb[r], c(2)), m.imul(sb, c(34)))
                sc.append(m.u2f(m.band(m.shr(ldW(blk), sh), c(255))))
                mn.append(m.u2f(m.band(m.shr(ldW(m.iadd(blk, c(1))), sh), c(255))))
                qb.append(m.iadd(m.iadd(blk, c(2)), sh))  # 2 + sub*8 words
            s = [[m.cf(0.0)] * NY for _ in range(R)]
            for wp in range(4):
                xl, xh = [], []
                for j in range(NY):
                    xo = m.iadd(m.imul(c(j), cols4), xb4)
                    vec = []
                    for off in (2 * wp, 2 * wp + 1, 8 + 2 * wp, 8 + 2 * wp + 1):
                        vv = m.load(v4, m.chain(p_v4, X, c(0), m.iadd(xo, c(off))))
                        vec.append([m.op("CompositeExtract", f, vv, k) for k in range(4)])
                    xl.append(vec[0] + vec[1])  # lo-nibble weights 8wp .. 8wp+7
                    xh.append(vec[2] + vec[3])  # hi-nibble weights 32+8wp ..
                for r in range(R):
                    w = [ldW(m.iadd(qb[r], c(2 * wp))), ldW(m.iadd(qb[r], c(2 * wp + 1)))]
                    for wi in range(2):
                        for b in range(4):
                            lo = m.u2f(m.band(m.shr(w[wi], c(8 * b)), c(15)))
                            hi = m.u2f(m.band(m.shr(w[wi], c(8 * b + 4)), c(15)))
                            for j in range(NY):
                                s[r][j] = m.fma(lo, xl[j][4 * wi + b], s[r][j])
                                s[r][j] = m.fma(hi, xh[j][4 * wi + b], s[r][j])
            for r in range(R):
                fsc = m.fmul(d[r], sc[r])
                fmn = m.fmul(dm[r], mn[r])
                for j in range(NY):
                    a = acc[r * NY + j]
                    t = m.fma(fsc, s[r][j], m.load(f, a))
                    t = m.fsub(t, m.fmul(fmn, gs[j]))
                    m.store(a, t)

        m.loop(lambda: m.ult(m.load(u, gv), ngroups), group_body,
               lambda: m.store(gv, m.iadd(m.load(u, gv), c(LANES))))
        rbase = m.imul(lane, c(K))
        for k in range(K):
            m.store(m.chain(p_wf, red, m.iadd(rbase, c(k))), m.load(f, acc[k]))
        m.barrier()

        def reduce_body():
            tot = m.cf(0.0)
            for i in range(LANES):
                tot = m.fadd(tot, m.load(f, m.chain(p_wf, red, m.iadd(c(i * K), lane))))
            r = m.op("UDiv", u, lane, c(NY))
            j = m.op("UMod", u, lane, c(NY))
            row = m.iadd(row0, r)
            m.if_(m.ult(row, rows),
                  lambda: m.store(m.chain(p_f, Y, c(0), m.iadd(ybase, m.iadd(m.imul(j, ystride), row))), tot))

        m.if_(m.ult(lane, c(K)), reduce_body)

    m.compute_main("main", (LANES, 1, 1), [lid, wid], body)
    return m.words()


def matvec_q4_rows(NY, LS=64):
    """One row per invocation: activations are read with uniform addresses
    (broadcast) and every invocation streams its own row."""
    m = Module()
    u, f = m.uint(), m.float()
    v4, v3u = m.vec(f, 4), m.vec(u, 3)
    W = m.ssbo(u, 4, 0, "W", readonly=True)
    X = m.ssbo(v4, 16, 1, "X", readonly=True)
    G = m.ssbo(f, 4, 2, "G", readonly=True)
    Y = m.ssbo(f, 4, 3, "Y")
    pc_t = m.struct([u] * 7, "PC", offsets=[0, 4, 8, 12, 16, 20, 24])
    PC = m.var("PushConstant", m.ptr("PushConstant", pc_t))
    gid = m.builtin("GlobalInvocationId", v3u)
    p_u = m.ptr("StorageBuffer", u)
    p_v4 = m.ptr("StorageBuffer", v4)
    p_f = m.ptr("StorageBuffer", f)
    p_pc = m.ptr("PushConstant", u)
    c = m.cu

    def ldW(idx):
        return m.load(u, m.chain(p_u, W, c(0), idx))

    def body():
        rows, cols, _ny, woff, rowwords, ystride, ybase = [m.load(u, m.chain(p_pc, PC, c(k))) for k in range(7)]
        row = m.op("CompositeExtract", u, m.load(v3u, gid), 0)

        def work():
            base = m.iadd(woff, m.imul(row, rowwords))
            d = m.bitcast_f(ldW(base))
            dm = m.bitcast_f(ldW(m.iadd(base, c(1))))
            nb = m.shr(cols, c(8))
            ngroups = m.shr(cols, c(6))
            cols4 = m.shr(cols, c(2))
            acc = [m.fvar(f) for _ in range(NY)]
            for a in acc:
                m.store(a, m.cf(0.0))
            sbv = m.fvar(u)
            m.store(sbv, c(0))

            def sb_body():
                sb = m.load(u, sbv)
                blk = m.iadd(m.iadd(base, c(2)), m.imul(sb, c(34)))
                scw = ldW(blk)
                mnw = ldW(m.iadd(blk, c(1)))
                for sub in range(4):
                    sc = m.u2f(m.band(m.shr(scw, c(8 * sub)), c(255)))
                    mn = m.u2f(m.band(m.shr(mnw, c(8 * sub)), c(255)))
                    xb = m.iadd(m.imul(sb, c(64)), c(16 * sub))
                    s = [m.cf(0.0)] * NY
                    for wq in range(8):
                        w = ldW(m.iadd(blk, c(2 + 8 * sub + wq)))
                        xl, xh = [], []
                        for j in range(NY):
                            xo = m.iadd(m.imul(c(j), cols4), xb)
                            vl = m.load(v4, m.chain(p_v4, X, c(0), m.iadd(xo, c(wq))))
                            vh = m.load(v4, m.chain(p_v4, X, c(0), m.iadd(xo, c(8 + wq))))
                            xl.append([m.op("CompositeExtract", f, vl, k) for k in range(4)])
                            xh.append([m.op("CompositeExtract", f, vh, k) for k in range(4)])
                        for b in range(4):
                            lo = m.u2f(m.band(m.shr(w, c(8 * b)), c(15)))
                            hi = m.u2f(m.band(m.shr(w, c(8 * b + 4)), c(15)))
                            for j in range(NY):
                                s[j] = m.fma(lo, xl[j][b], s[j])
                                s[j] = m.fma(hi, xh[j][b], s[j])
                    fsc = m.fmul(d, sc)
                    fmn = m.fmul(dm, mn)
                    gi = m.iadd(m.imul(sb, c(4)), c(sub))
                    for j in range(NY):
                        gs = m.load(f, m.chain(p_f, G, c(0), m.iadd(m.imul(c(j), ngroups), gi)))
                        t = m.fma(fsc, s[j], m.load(f, acc[j]))
                        m.store(acc[j], m.fsub(t, m.fmul(fmn, gs)))

            m.loop(lambda: m.ult(m.load(u, sbv), nb), sb_body,
                   lambda: m.store(sbv, m.iadd(m.load(u, sbv), c(1))))
            for j in range(NY):
                m.store(m.chain(p_f, Y, c(0), m.iadd(ybase, m.iadd(m.imul(c(j), ystride), row))), m.load(f, acc[j]))

        m.if_(m.ult(row, rows), work)

    m.compute_main("main", (LS, 1, 1), [gid], body)
    return m.words()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "src", "gpu_shaders.h")
    kernels = {"matvec_q4_ny%d" % n: matvec_q4_rows(n) for n in (1, 2, 3, 4)}
    with open(out, "w") as fo:
        fo.write("// Generated by tools/gen_shaders.py. Do not edit.\n#pragma once\n#include <stdint.h>\n\n")
        fo.write("#define IK_GPU_ROWS_PER_WG 64\n\n")
        for name, words in kernels.items():
            fo.write("static const uint32_t spv_%s[%d] = {\n" % (name, len(words)))
            for i in range(0, len(words), 8):
                fo.write("    " + ", ".join("0x%08x" % w for w in words[i:i + 8]) + ",\n")
            fo.write("};\n\n")
    print("wrote %s: %s" % (out, ", ".join("%s (%d words)" % (k, len(v)) for k, v in kernels.items())))


if __name__ == "__main__":
    main()
