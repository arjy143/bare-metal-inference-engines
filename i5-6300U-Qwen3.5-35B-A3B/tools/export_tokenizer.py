#!/usr/bin/env python3
"""Convert a HuggingFace byte-level BPE tokenizer.json (Qwen3.5) into the
compact binary format read by the IK engine (stdlib only).

Format (little endian):
  "IKT1" u32 vocab_size u32 n_merges u32 n_added
  vocab_size x (u16 len, bytes)            raw token bytes (len 0 = unused id)
  n_merges   x (u32 left, u32 right, u32 merged)   in rank order
  n_added    x (u32 id, u8 special, u16 len, bytes)
  u32 eos_id u32 pad_id
"""
import json
import struct
import sys


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def main():
    if len(sys.argv) < 3:
        print("usage: export_tokenizer.py tokenizer.json out.tok [tokenizer_config.json]")
        sys.exit(1)
    tj = json.load(open(sys.argv[1], encoding="utf-8"))
    model = tj["model"]
    assert model["type"] == "BPE", "only BPE tokenizers are supported"
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    def tok_bytes(s):
        return bytes(u2b[ch] for ch in s)

    vocab = model["vocab"]
    added = tj.get("added_tokens", [])
    size = max(list(vocab.values()) + [a["id"] for a in added]) + 1
    table = [b""] * size
    for s, i in vocab.items():
        table[i] = tok_bytes(s)
    for a in added:
        table[a["id"]] = a["content"].encode("utf-8")

    merges = []
    for m in model["merges"]:
        if isinstance(m, str):
            l, r = m.split(" ", 1)
        else:
            l, r = m
        merges.append((vocab[l], vocab[r], vocab[l + r]))

    eos_id = pad_id = 0
    if len(sys.argv) > 3:
        cfg = json.load(open(sys.argv[3], encoding="utf-8"))
        name2id = {a["content"]: a["id"] for a in added}
        eos_id = name2id.get(cfg.get("eos_token"), 0)
        pad_id = name2id.get(cfg.get("pad_token"), 0)
    else:
        for a in added:
            if a["content"] == "<|im_end|>":
                eos_id = a["id"]
            if a["content"] == "<|endoftext|>":
                pad_id = a["id"]

    with open(sys.argv[2], "wb") as f:
        f.write(b"IKT1")
        f.write(struct.pack("<III", size, len(merges), len(added)))
        for b in table:
            f.write(struct.pack("<H", len(b)))
            f.write(b)
        for l, r, m in merges:
            f.write(struct.pack("<III", l, r, m))
        for a in added:
            c = a["content"].encode("utf-8")
            f.write(struct.pack("<IBH", a["id"], 1 if a.get("special") else 0, len(c)))
            f.write(c)
        f.write(struct.pack("<II", eos_id, pad_id))
    print(f"wrote {sys.argv[2]}: vocab {size}, merges {len(merges)}, added {len(added)}, eos {eos_id}")


if __name__ == "__main__":
    main()
