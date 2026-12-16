#!/usr/bin/env python3
"""Pure-Python (float64) reference forward pass of Qwen3.5-MoE, transcribed
from transformers' modeling_qwen3_5_moe.py (and vLLM's qwen3_5_mtp.py for the
MTP head). Stdlib only; intended for tiny test models.

usage: ref_forward.py MODEL_DIR tok0,tok1,...  > ref.json
Output: {"logits": [[V floats] per position], "mtp": [[V floats] for pairs p=0..n-2]}
"""
import json
import math
import os
import struct
import sys


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = data[a:b]
        if info["dtype"] == "F32":
            vals = list(struct.unpack("<%df" % (len(raw) // 4), raw))
        elif info["dtype"] == "BF16":
            hs = struct.unpack("<%dH" % (len(raw) // 2), raw)
            vals = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in hs]
        else:
            raise ValueError(info["dtype"])
        out[name] = (info["shape"], vals)
    return out


class W:
    def __init__(self, tensors):
        self.t = tensors

    def mat(self, name):
        shape, vals = self.t[name]
        cols = shape[-1]
        rows = len(vals) // cols
        return [vals[r * cols:(r + 1) * cols] for r in range(rows)]

    def vec(self, name):
        return self.t[name][1]


def matvec(m, x):
    return [sum(a * b for a, b in zip(row, x)) for row in m]


def rmsnorm(x, w, eps, plus1=True):
    ms = sum(v * v for v in x) / len(x)
    r = 1.0 / math.sqrt(ms + eps)
    return [v * r * ((1.0 + wi) if plus1 else wi) for v, wi in zip(x, w)]


def silu(x):
    return x / (1.0 + math.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def softplus(x):
    return x if x > 20 else math.log1p(math.exp(x))


def l2norm(x, eps=1e-6):
    r = 1.0 / math.sqrt(sum(v * v for v in x) + eps)
    return [v * r for v in x]


class Model:
    def __init__(self, d):
        cfg = json.load(open(os.path.join(d, "config.json")))
        self.c = cfg.get("text_config", cfg)
        self.w = W(load_safetensors(os.path.join(d, "model.safetensors")))
        c = self.c
        self.H = c["hidden_size"]
        self.eps = c["rms_norm_eps"]
        rp = c["rope_parameters"]
        self.theta = rp["rope_theta"]
        self.rope_dim = int(c["head_dim"] * rp.get("partial_rotary_factor", 1.0))
        self.cache = {}

    # ---------------- gated delta net ----------------
    def deltanet(self, pfx, h, st):
        c, w = self.c, self.w
        nk, nv, dk, dv = (c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"],
                          c["linear_value_head_dim"])
        K = c["linear_conv_kernel_dim"]
        kd = nk * dk
        qkv = matvec(w.mat(pfx + ".in_proj_qkv.weight"), h)
        z = matvec(w.mat(pfx + ".in_proj_z.weight"), h)
        b = matvec(w.mat(pfx + ".in_proj_b.weight"), h)
        a = matvec(w.mat(pfx + ".in_proj_a.weight"), h)
        hist = st.setdefault("conv", [])
        hist.append(qkv)
        convw = w.mat(pfx + ".conv1d.weight")  # [C][K] (shape C,1,K)
        conv = []
        T = len(hist)
        for ch in range(len(qkv)):
            s = 0.0
            for k in range(K):
                t = T - K + k
                if t >= 0:
                    s += convw[ch][k] * hist[t][ch]
            conv.append(silu(s))
        q = conv[:kd]
        kk = conv[kd:2 * kd]
        v = conv[2 * kd:]
        A_log = w.vec(pfx + ".A_log")
        dt_bias = w.vec(pfx + ".dt_bias")
        normw = w.vec(pfx + ".norm.weight")
        S = st.setdefault("S", [[[0.0] * dv for _ in range(dk)] for _ in range(nv)])
        out = []
        ratio = nv // nk
        for hh in range(nv):
            kh = hh // ratio
            qh = [x / math.sqrt(dk) for x in l2norm(q[kh * dk:(kh + 1) * dk])]
            khv = l2norm(kk[kh * dk:(kh + 1) * dk])
            vh = v[hh * dv:(hh + 1) * dv]
            beta = sigmoid(b[hh])
            g = -math.exp(A_log[hh]) * softplus(a[hh] + dt_bias[hh])
            eg = math.exp(g)
            Sh = S[hh]
            for i in range(dk):
                for j in range(dv):
                    Sh[i][j] *= eg
            kv_mem = [sum(Sh[i][j] * khv[i] for i in range(dk)) for j in range(dv)]
            delta = [(vh[j] - kv_mem[j]) * beta for j in range(dv)]
            for i in range(dk):
                for j in range(dv):
                    Sh[i][j] += khv[i] * delta[j]
            o = [sum(Sh[i][j] * qh[i] for i in range(dk)) for j in range(dv)]
            o = rmsnorm(o, normw, self.eps, plus1=False)
            zh = z[hh * dv:(hh + 1) * dv]
            out += [o[j] * silu(zh[j]) for j in range(dv)]
        return matvec(w.mat(pfx + ".out_proj.weight"), out)

    # ---------------- gated attention ----------------
    def rope(self, x, pos):
        d = self.rope_dim
        half = d // 2
        y = list(x)
        for i in range(half):
            f = pos * (self.theta ** (-2.0 * i / d))
            cs, sn = math.cos(f), math.sin(f)
            a, b = x[i], x[i + half]
            y[i] = a * cs - b * sn
            y[i + half] = b * cs + a * sn
        return y

    def attention(self, pfx, h, st, pos):
        c, w = self.c, self.w
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        qg = matvec(w.mat(pfx + ".q_proj.weight"), h)
        kf = matvec(w.mat(pfx + ".k_proj.weight"), h)
        vf = matvec(w.mat(pfx + ".v_proj.weight"), h)
        qn, kn = w.vec(pfx + ".q_norm.weight"), w.vec(pfx + ".k_norm.weight")
        keys = st.setdefault("k", [])
        vals = st.setdefault("v", [])
        ks, vs = [], []
        for g in range(nkv):
            ks.append(self.rope(rmsnorm(kf[g * hd:(g + 1) * hd], kn, self.eps), pos))
            vs.append(vf[g * hd:(g + 1) * hd])
        keys.append(ks)
        vals.append(vs)
        out = []
        for hh in range(nh):
            q = self.rope(rmsnorm(qg[hh * 2 * hd: hh * 2 * hd + hd], qn, self.eps), pos)
            gate = qg[hh * 2 * hd + hd:(hh + 1) * 2 * hd]
            g = hh // (nh // nkv)
            sc = [sum(a * b for a, b in zip(q, keys[t][g])) / math.sqrt(hd) for t in range(len(keys))]
            mx = max(sc)
            e = [math.exp(s - mx) for s in sc]
            tot = sum(e)
            o = [sum(e[t] * vals[t][g][d] for t in range(len(keys))) / tot for d in range(hd)]
            out += [o[d] * sigmoid(gate[d]) for d in range(hd)]
        return matvec(w.mat(pfx + ".o_proj.weight"), out)

    # ---------------- MoE ----------------
    def moe(self, pfx, h):
        c, w = self.c, self.w
        E, K, I = c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"]
        logits = matvec(w.mat(pfx + ".gate.weight"), h)
        mx = max(logits)
        p = [math.exp(l - mx) for l in logits]
        s = sum(p)
        p = [x / s for x in p]
        top = sorted(range(E), key=lambda e: -p[e])[:K]
        tw = [p[e] for e in top]
        ts = sum(tw)
        tw = [x / ts for x in tw]
        out = [0.0] * self.H
        fused = (pfx + ".experts.gate_up_proj") in w.t
        for e, wt in zip(top, tw):
            if fused:
                shape, vals = w.t[pfx + ".experts.gate_up_proj"]
                H = self.H
                gu = [vals[(e * 2 * I + r) * H:(e * 2 * I + r + 1) * H] for r in range(2 * I)]
                gate, up = gu[:I], gu[I:]
                shape, vals = w.t[pfx + ".experts.down_proj"]
                down = [vals[(e * H + r) * I:(e * H + r + 1) * I] for r in range(H)]
            else:
                gate = w.mat(pfx + ".experts.%d.gate_proj.weight" % e)
                up = w.mat(pfx + ".experts.%d.up_proj.weight" % e)
                down = w.mat(pfx + ".experts.%d.down_proj.weight" % e)
            hh = [silu(a) * b for a, b in zip(matvec(gate, h), matvec(up, h))]
            y = matvec(down, hh)
            out = [o + wt * v for o, v in zip(out, y)]
        sg = sigmoid(matvec(w.mat(pfx + ".shared_expert_gate.weight"), h)[0])
        hh = [silu(a) * b for a, b in zip(matvec(w.mat(pfx + ".shared_expert.gate_proj.weight"), h),
                                          matvec(w.mat(pfx + ".shared_expert.up_proj.weight"), h))]
        y = matvec(w.mat(pfx + ".shared_expert.down_proj.weight"), hh)
        return [o + sg * v for o, v in zip(out, y)]

    def layer(self, pfx, full, x, pos):
        w = self.w
        st = self.cache.setdefault(pfx, {})
        h = rmsnorm(x, w.vec(pfx + ".input_layernorm.weight"), self.eps)
        if full:
            o = self.attention(pfx + ".self_attn", h, st, pos)
        else:
            o = self.deltanet(pfx + ".linear_attn", h, st)
        x = [a + b for a, b in zip(x, o)]
        h = rmsnorm(x, w.vec(pfx + ".post_attention_layernorm.weight"), self.eps)
        o = self.moe(pfx + ".mlp", h)
        return [a + b for a, b in zip(x, o)]

    def embed(self, tok):
        shape, vals = self.w.t["model.language_model.embed_tokens.weight"]
        H = shape[1]
        return vals[tok * H:(tok + 1) * H]

    def forward(self, tok, pos):
        x = self.embed(tok)
        for l, t in enumerate(self.c["layer_types"]):
            x = self.layer("model.language_model.layers.%d" % l, t == "full_attention", x, pos)
        hn = rmsnorm(x, self.w.vec("model.language_model.norm.weight"), self.eps)
        return matvec(self.w.mat("lm_head.weight"), hn), hn

    def mtp(self, h, next_tok, pos):
        w = self.w
        e = rmsnorm(self.embed(next_tok), w.vec("mtp.pre_fc_norm_embedding.weight"), self.eps)
        hn = rmsnorm(h, w.vec("mtp.pre_fc_norm_hidden.weight"), self.eps)
        x = matvec(w.mat("mtp.fc.weight"), e + hn)
        x = self.layer("mtp.layers.0", True, x, pos)
        x = rmsnorm(x, w.vec("mtp.norm.weight"), self.eps)
        return matvec(w.mat("lm_head.weight"), x)


def main():
    m = Model(sys.argv[1])
    toks = [int(t) for t in sys.argv[2].split(",")]
    logits, hidden = [], []
    for p, t in enumerate(toks):
        lg, hn = m.forward(t, p)
        logits.append(lg)
        hidden.append(hn)
    mtp = []
    for p in range(len(toks) - 1):
        mtp.append(m.mtp(hidden[p], toks[p + 1], p))
    json.dump({"logits": logits, "mtp": mtp}, sys.stdout)


if __name__ == "__main__":
    main()
