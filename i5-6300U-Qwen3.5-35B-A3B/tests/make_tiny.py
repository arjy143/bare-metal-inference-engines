#!/usr/bin/env python3
"""Create a tiny random Qwen3.5-MoE checkpoint in HuggingFace layout
(config.json + model.safetensors) for end-to-end correctness tests.
Stdlib only. Usage: make_tiny.py OUT_DIR [seed] [dtype F32|BF16]"""
import json
import os
import random
import struct
import sys

CFG = {
    "hidden_size": 64,
    "vocab_size": 160,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 64,
    "linear_conv_kernel_dim": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 48,
    "rms_norm_eps": 1e-6,
    "mtp_num_hidden_layers": 1,
    "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25, "rope_type": "default",
                        "mrope_section": [11, 11, 10], "mrope_interleaved": True},
}


# variant with every matmul input dim a multiple of 256 (exercises quantised kernels)
CFG_Q = dict(CFG, hidden_size=256, head_dim=64, linear_value_head_dim=64, linear_key_head_dim=64,
             moe_intermediate_size=256, shared_expert_intermediate_size=256)


TAME = False  # small residual branches + decisive routing (near-linear error propagation)


def tensors(cfg, rnd):
    H = cfg["hidden_size"]
    V = cfg["vocab_size"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    nk, nv, dk, dv = (cfg["linear_num_key_heads"], cfg["linear_num_value_heads"],
                      cfg["linear_key_head_dim"], cfg["linear_value_head_dim"])
    K = cfg["linear_conv_kernel_dim"]
    E, I, SI = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["shared_expert_intermediate_size"]
    out = {}

    def mat(name, shape, scale=None):
        n = 1
        for s in shape:
            n *= s
        sc = scale if scale is not None else 1.0 / (shape[-1] ** 0.5)
        if TAME and any(t in name for t in ("out_proj", "o_proj", "down_proj")):
            sc *= 0.15
        if TAME and name.endswith("mlp.gate.weight"):
            sc *= 6.0
        out[name] = (shape, [rnd.gauss(0, sc) for _ in range(n)])

    def vec(name, n, mean=0.0, sd=0.1):
        out[name] = ([n], [mean + rnd.gauss(0, sd) for _ in range(n)])

    def layer(pfx, full, fused_experts):
        vec(pfx + ".input_layernorm.weight", H)
        vec(pfx + ".post_attention_layernorm.weight", H)
        if full:
            mat(pfx + ".self_attn.q_proj.weight", [nh * hd * 2, H])
            mat(pfx + ".self_attn.k_proj.weight", [nkv * hd, H])
            mat(pfx + ".self_attn.v_proj.weight", [nkv * hd, H])
            mat(pfx + ".self_attn.o_proj.weight", [H, nh * hd])
            vec(pfx + ".self_attn.q_norm.weight", hd)
            vec(pfx + ".self_attn.k_norm.weight", hd)
        else:
            cd = 2 * nk * dk + nv * dv
            mat(pfx + ".linear_attn.in_proj_qkv.weight", [cd, H])
            mat(pfx + ".linear_attn.in_proj_z.weight", [nv * dv, H])
            mat(pfx + ".linear_attn.in_proj_b.weight", [nv, H])
            mat(pfx + ".linear_attn.in_proj_a.weight", [nv, H])
            mat(pfx + ".linear_attn.conv1d.weight", [cd, 1, K], scale=0.5)
            out[pfx + ".linear_attn.A_log"] = ([nv], [rnd.uniform(-1.0, 1.5) for _ in range(nv)])
            out[pfx + ".linear_attn.dt_bias"] = ([nv], [rnd.uniform(-0.5, 1.0) for _ in range(nv)])
            vec(pfx + ".linear_attn.norm.weight", dv, mean=1.0)
            mat(pfx + ".linear_attn.out_proj.weight", [H, nv * dv])
        mat(pfx + ".mlp.gate.weight", [E, H], scale=0.5)
        mat(pfx + ".mlp.shared_expert_gate.weight", [1, H])
        mat(pfx + ".mlp.shared_expert.gate_proj.weight", [SI, H])
        mat(pfx + ".mlp.shared_expert.up_proj.weight", [SI, H])
        mat(pfx + ".mlp.shared_expert.down_proj.weight", [H, SI])
        if fused_experts:
            mat(pfx + ".mlp.experts.gate_up_proj", [E, 2 * I, H])
            mat(pfx + ".mlp.experts.down_proj", [E, H, I])
        else:
            for e in range(E):
                mat(pfx + ".mlp.experts.%d.gate_proj.weight" % e, [I, H])
                mat(pfx + ".mlp.experts.%d.up_proj.weight" % e, [I, H])
                mat(pfx + ".mlp.experts.%d.down_proj.weight" % e, [H, I])

    mat("model.language_model.embed_tokens.weight", [V, H], scale=1.0)
    for l, t in enumerate(cfg["layer_types"]):
        layer("model.language_model.layers.%d" % l, t == "full_attention", True)
    vec("model.language_model.norm.weight", H)
    mat("lm_head.weight", [V, H])
    mat("mtp.fc.weight", [H, 2 * H])
    vec("mtp.pre_fc_norm_embedding.weight", H)
    vec("mtp.pre_fc_norm_hidden.weight", H)
    vec("mtp.norm.weight", H)
    layer("mtp.layers.0", True, False)
    return out


def f32_to_bf16_bits(f):
    b = struct.unpack("<I", struct.pack("<f", f))[0]
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


def bf16_bits_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", h << 16))[0]


def write_safetensors(path, tens, dtype):
    header = {}
    blobs = []
    off = 0
    for name, (shape, data) in tens.items():
        if dtype == "BF16":
            raw = b"".join(struct.pack("<H", f32_to_bf16_bits(v)) for v in data)
        else:
            raw = struct.pack("<%df" % len(data), *data)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def main():
    out_dir = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    dtype = sys.argv[3] if len(sys.argv) > 3 else "F32"
    global CFG
    global TAME
    if len(sys.argv) > 4 and "q" in sys.argv[4]:
        CFG = CFG_Q
    if len(sys.argv) > 4 and "tame" in sys.argv[4]:
        TAME = True
    os.makedirs(out_dir, exist_ok=True)
    rnd = random.Random(seed)
    tens = tensors(CFG, rnd)
    if dtype == "BF16":  # make reference values exactly representable
        tens = {k: (s, [bf16_bits_to_f32(f32_to_bf16_bits(v)) for v in d]) for k, (s, d) in tens.items()}
    write_safetensors(os.path.join(out_dir, "model.safetensors"), tens, dtype)
    cfg = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
           "text_config": dict(CFG, model_type="qwen3_5_moe_text"), "tie_word_embeddings": False}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print("wrote tiny model to", out_dir)


if __name__ == "__main__":
    main()
