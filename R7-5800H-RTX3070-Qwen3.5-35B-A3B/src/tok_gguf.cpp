// Build the byte-level BPE tokenizer (tokenizer.c, "IKT1" blob) from the
// vocabulary and merges stored in the GGUF file.
#include "tok_gguf.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static int utf8_next(const std::string &s, size_t &i) {
    unsigned char c = s[i];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    int cp = len == 1 ? c : c & (0x7f >> len);
    for (int k = 1; k < len && i + k < s.size(); k++) cp = (cp << 6) | (s[i + k] & 0x3f);
    i += len;
    return cp;
}

ik_tokenizer *tokenizer_from_gguf(const Gguf &g) {
    auto it_tok = g.kv.find("tokenizer.ggml.tokens");
    auto it_type = g.kv.find("tokenizer.ggml.token_type");
    auto it_mer = g.kv.find("tokenizer.ggml.merges");
    if (it_tok == g.kv.end() || it_mer == g.kv.end()) return nullptr;
    const auto &toks = it_tok->second.as;
    const auto &merges = it_mer->second.as;
    std::vector<int64_t> types;
    if (it_type != g.kv.end()) types = it_type->second.ai;
    // GPT-2 byte <-> unicode mapping
    int u2b[512];
    for (int i = 0; i < 512; i++) u2b[i] = -1;
    {
        std::vector<int> bs, cs;
        for (int b = '!'; b <= '~'; b++) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.push_back(b);
        cs = bs;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            bool found = false;
            for (int x : bs) if (x == b) { found = true; break; }
            if (!found) { bs.push_back(b); cs.push_back(256 + n); n++; }
        }
        for (size_t i = 0; i < bs.size(); i++) u2b[cs[i]] = bs[i];
    }
    const size_t V = toks.size();
    std::vector<std::string> raw(V);
    std::unordered_map<std::string, int> id_of;
    id_of.reserve(V * 2);
    for (size_t i = 0; i < V; i++) {
        id_of[toks[i]] = (int)i;
        int ty = i < types.size() ? (int)types[i] : 1;
        if (ty == 1) {
            std::string b;
            size_t k = 0;
            bool ok = true;
            while (k < toks[i].size()) {
                int cp = utf8_next(toks[i], k);
                if (cp < 512 && u2b[cp] >= 0) b.push_back((char)u2b[cp]);
                else { ok = false; break; }
            }
            raw[i] = ok ? b : toks[i];
        } else {
            raw[i] = toks[i];
        }
    }
    std::vector<uint8_t> blob;
    auto put32 = [&](uint32_t v) { blob.insert(blob.end(), (uint8_t *)&v, (uint8_t *)&v + 4); };
    auto put16 = [&](uint16_t v) { blob.insert(blob.end(), (uint8_t *)&v, (uint8_t *)&v + 2); };
    blob.insert(blob.end(), {'I', 'K', 'T', '1'});
    std::vector<uint32_t> mtrip;
    for (const auto &m : merges) {
        size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        auto a = id_of.find(m.substr(0, sp)), b = id_of.find(m.substr(sp + 1)), c = id_of.find(m.substr(0, sp) + m.substr(sp + 1));
        if (a == id_of.end() || b == id_of.end() || c == id_of.end()) continue;
        mtrip.push_back(a->second);
        mtrip.push_back(b->second);
        mtrip.push_back(c->second);
    }
    std::vector<int> added;
    for (size_t i = 0; i < V; i++) {
        int ty = i < types.size() ? (int)types[i] : 1;
        if (ty == 3 || ty == 4) added.push_back((int)i);
    }
    put32((uint32_t)V);
    put32((uint32_t)(mtrip.size() / 3));
    put32((uint32_t)added.size());
    for (size_t i = 0; i < V; i++) {
        put16((uint16_t)raw[i].size());
        blob.insert(blob.end(), raw[i].begin(), raw[i].end());
    }
    for (uint32_t v : mtrip) put32(v);
    for (int id : added) {
        put32((uint32_t)id);
        blob.push_back(types[id] == 3 ? 1 : 0);
        put16((uint16_t)raw[id].size());
        blob.insert(blob.end(), raw[id].begin(), raw[id].end());
    }
    auto im_end = id_of.find("<|im_end|>");
    put32(im_end != id_of.end() ? (uint32_t)im_end->second : (uint32_t)g.get_int("tokenizer.ggml.eos_token_id", 0));
    put32((uint32_t)g.get_int("tokenizer.ggml.padding_token_id", 0));
    return ik_tok_load_blob(blob.data(), blob.size());
}
