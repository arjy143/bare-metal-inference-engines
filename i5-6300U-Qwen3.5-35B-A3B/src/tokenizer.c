#include "tokenizer.h"
#include "common.h"
#include "unicode_tables.h"

typedef struct {
    uint64_t key; // (left << 32) | right, 0 = empty  (stored +1 to avoid 0 key)
    uint32_t rank;
    uint32_t merged;
} merge_ent;

typedef struct {
    int id;
    int special;
    int len;
    const char *str;
} added_tok;

struct ik_tokenizer {
    int vocab;
    const char **piece;
    int *piece_len;
    char *pool;
    merge_ent *mt;
    uint64_t mt_mask;
    int byte_id[256];
    added_tok *added;
    int n_added;
    int eos, pad;
    uint8_t *is_special;
};

// ---------------------------------------------------------------------------
// Unicode helpers
// ---------------------------------------------------------------------------
static int in_ranges(const uint32_t (*r)[2], int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid - 1;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}

enum { C_L = 1, C_M = 2, C_N = 4, C_S = 8 };

static int is_ws(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static int cls(uint32_t c) {
    if (c < 128) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return C_L;
        if (c >= '0' && c <= '9') return C_N;
        if (is_ws(c)) return C_S;
        return 0;
    }
    if (is_ws(c)) return C_S;
    if (in_ranges(uc_letter, UC_LETTER_N, c)) return C_L;
    if (in_ranges(uc_mark, UC_MARK_N, c)) return C_M;
    if (in_ranges(uc_number, UC_NUMBER_N, c)) return C_N;
    return 0;
}

// decode one UTF-8 codepoint; invalid bytes decode as themselves (len 1)
static int utf8_dec(const unsigned char *s, int n, uint32_t *cp) {
    unsigned c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    int len = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (len == 1 || len > n) { *cp = 0xDC00 + c; return 1; }
    uint32_t v = c & (0x7F >> len);
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = 0xDC00 + c; return 1; }
        v = (v << 6) | (s[i] & 0x3F);
    }
    *cp = v;
    return len;
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------
static uint64_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static void mt_insert(ik_tokenizer *t, uint32_t a, uint32_t b, uint32_t rank, uint32_t merged) {
    uint64_t key = (((uint64_t)a << 32) | b) + 1;
    uint64_t i = hash64(key) & t->mt_mask;
    while (t->mt[i].key && t->mt[i].key != key) i = (i + 1) & t->mt_mask;
    if (t->mt[i].key == key) return; // keep lowest rank
    t->mt[i].key = key;
    t->mt[i].rank = rank;
    t->mt[i].merged = merged;
}

static const merge_ent *mt_find(const ik_tokenizer *t, uint32_t a, uint32_t b) {
    uint64_t key = (((uint64_t)a << 32) | b) + 1;
    uint64_t i = hash64(key) & t->mt_mask;
    while (t->mt[i].key) {
        if (t->mt[i].key == key) return &t->mt[i];
        i = (i + 1) & t->mt_mask;
    }
    return NULL;
}

typedef struct {
    const uint8_t *p, *end;
} rd;
static uint32_t rd32(rd *r) {
    IK_CHECK(r->p + 4 <= r->end, "tokenizer: truncated");
    uint32_t v;
    memcpy(&v, r->p, 4);
    r->p += 4;
    return v;
}
static uint16_t rd16(rd *r) {
    IK_CHECK(r->p + 2 <= r->end, "tokenizer: truncated");
    uint16_t v;
    memcpy(&v, r->p, 2);
    r->p += 2;
    return v;
}

ik_tokenizer *ik_tok_load_blob(const uint8_t *data, size_t size) {
    rd r = {data, data + size};
    IK_CHECK(size > 16 && memcmp(data, "IKT1", 4) == 0, "tokenizer: bad magic");
    r.p += 4;
    ik_tokenizer *t = ik_calloc(sizeof(*t));
    t->vocab = rd32(&r);
    uint32_t nm = rd32(&r);
    t->n_added = rd32(&r);
    t->piece = ik_calloc(sizeof(char *) * t->vocab);
    t->piece_len = ik_calloc(sizeof(int) * t->vocab);
    t->pool = ik_malloc(size);
    t->is_special = ik_calloc(t->vocab);
    char *pp = t->pool;
    for (int i = 0; i < t->vocab; i++) {
        int len = rd16(&r);
        IK_CHECK(r.p + len <= r.end, "tokenizer: truncated");
        memcpy(pp, r.p, len);
        t->piece[i] = pp;
        t->piece_len[i] = len;
        pp += len;
        r.p += len;
    }
    uint64_t cap = 1;
    while (cap < (uint64_t)nm * 2 + 16) cap <<= 1;
    t->mt = ik_calloc(sizeof(merge_ent) * cap);
    t->mt_mask = cap - 1;
    for (uint32_t i = 0; i < nm; i++) {
        uint32_t a = rd32(&r), b = rd32(&r), m = rd32(&r);
        mt_insert(t, a, b, i, m);
    }
    t->added = ik_calloc(sizeof(added_tok) * (t->n_added + 1));
    for (int i = 0; i < t->n_added; i++) {
        t->added[i].id = rd32(&r);
        IK_CHECK(r.p < r.end, "tokenizer: truncated");
        t->added[i].special = *r.p++;
        t->added[i].len = rd16(&r);
        t->added[i].str = pp;
        memcpy(pp, r.p, t->added[i].len);
        pp += t->added[i].len;
        r.p += t->added[i].len;
        if (t->added[i].special && t->added[i].id < t->vocab) t->is_special[t->added[i].id] = 1;
    }
    t->eos = rd32(&r);
    t->pad = rd32(&r);
    for (int b = 0; b < 256; b++) t->byte_id[b] = -1;
    for (int i = 0; i < t->vocab; i++)
        if (t->piece_len[i] == 1 && t->byte_id[(uint8_t)t->piece[i][0]] < 0) {
            int is_added = 0;
            for (int k = 0; k < t->n_added; k++)
                if (t->added[k].id == i) is_added = 1;
            if (!is_added) t->byte_id[(uint8_t)t->piece[i][0]] = i;
        }
    for (int b = 0; b < 256; b++) IK_CHECK(t->byte_id[b] >= 0, "tokenizer: no token for byte %d", b);
    return t;
}

ik_tokenizer *ik_tok_load_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = ik_malloc(n);
    IK_CHECK(fread(buf, 1, n, f) == (size_t)n, "read %s", path);
    fclose(f);
    ik_tokenizer *t = ik_tok_load_blob(buf, n);
    free(buf);
    return t;
}

void ik_tok_free(ik_tokenizer *t) {
    if (!t) return;
    free(t->piece);
    free(t->piece_len);
    free(t->pool);
    free(t->mt);
    free(t->added);
    free(t->is_special);
    free(t);
}

int ik_tok_vocab(const ik_tokenizer *t) { return t->vocab; }
int ik_tok_eos(const ik_tokenizer *t) { return t->eos; }
int ik_tok_is_special(const ik_tokenizer *t, int id) { return id >= 0 && id < t->vocab && t->is_special[id]; }

const char *ik_tok_piece(const ik_tokenizer *t, int id, int *len) {
    if (id < 0 || id >= t->vocab) {
        *len = 0;
        return "";
    }
    *len = t->piece_len[id];
    return t->piece[id];
}

int ik_tok_find(const ik_tokenizer *t, const char *s) {
    size_t n = strlen(s);
    for (int i = 0; i < t->n_added; i++)
        if ((size_t)t->added[i].len == n && memcmp(t->added[i].str, s, n) == 0) return t->added[i].id;
    return -1;
}

// ---------------------------------------------------------------------------
// BPE on one pre-token
// ---------------------------------------------------------------------------
static int bpe_piece(const ik_tokenizer *t, const unsigned char *s, int n, int *out, int max) {
    int stackbuf[256];
    int *ids = n <= 256 ? stackbuf : ik_malloc(sizeof(int) * n);
    int len = n;
    for (int i = 0; i < n; i++) ids[i] = t->byte_id[s[i]];
    while (len > 1) {
        uint32_t best_rank = UINT32_MAX;
        int best_i = -1;
        uint32_t best_m = 0;
        for (int i = 0; i + 1 < len; i++) {
            const merge_ent *e = mt_find(t, ids[i], ids[i + 1]);
            if (e && e->rank < best_rank) {
                best_rank = e->rank;
                best_i = i;
                best_m = e->merged;
            }
        }
        if (best_i < 0) break;
        ids[best_i] = best_m;
        memmove(ids + best_i + 1, ids + best_i + 2, sizeof(int) * (len - best_i - 2));
        len--;
    }
    int w = 0;
    for (int i = 0; i < len && w < max; i++) out[w++] = ids[i];
    if (ids != stackbuf) free(ids);
    return w;
}

// ---------------------------------------------------------------------------
// Pre-tokenizer: hand-written equivalent of
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// ---------------------------------------------------------------------------
typedef struct {
    uint32_t cp;
    int off; // byte offset
    int cls;
} cpinfo;

static int pretok_match(const cpinfo *c, int n, int i) {
    // returns end index (exclusive, in codepoints) of the match starting at i
    uint32_t c0 = c[i].cp;
    // 1. contractions
    if (c0 == '\'' && i + 1 < n) {
        uint32_t a = c[i + 1].cp | 0x20;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            if (c[i + 1].cp < 128) return i + 2;
        }
        if (i + 2 < n && c[i + 1].cp < 128 && c[i + 2].cp < 128) {
            uint32_t b = c[i + 2].cp | 0x20;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
        int k0 = c[i].cls;
        int prefix_ok = !(c0 == '\r' || c0 == '\n' || (k0 & (C_L | C_N)));
        if (prefix_ok && i + 1 < n && (c[i + 1].cls & (C_L | C_M))) {
            int j = i + 1;
            while (j < n && (c[j].cls & (C_L | C_M))) j++;
            return j;
        }
        if (k0 & (C_L | C_M)) {
            int j = i;
            while (j < n && (c[j].cls & (C_L | C_M))) j++;
            return j;
        }
    }
    // 3. \p{N}
    if (c[i].cls & C_N) return i + 1;
    // 4. ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
    {
        int j = i;
        if (c0 == ' ' && i + 1 < n && c[i + 1].cls == 0) j = i + 1;
        if (c[j].cls == 0) {
            while (j < n && c[j].cls == 0) j++;
            while (j < n && (c[j].cp == '\r' || c[j].cp == '\n')) j++;
            return j;
        }
    }
    // whitespace alternatives
    if (c[i].cls & C_S) {
        int end = i;
        while (end < n && (c[end].cls & C_S)) end++;
        // 5. \s*[\r\n]+ : ends after the last CR/LF in the run
        int last_nl = -1;
        for (int j = i; j < end; j++)
            if (c[j].cp == '\r' || c[j].cp == '\n') last_nl = j;
        if (last_nl >= 0) return last_nl + 1;
        // 6. \s+(?!\S)
        if (end == n) return end;
        if (end - i >= 2) return end - 1;
        // 7. \s+
        return end;
    }
    return i + 1; // unreachable in practice
}

static int encode_plain(const ik_tokenizer *t, const unsigned char *s, int nbytes, int *out, int max) {
    if (nbytes <= 0) return 0;
    cpinfo *c = ik_malloc(sizeof(cpinfo) * (nbytes + 1));
    int n = 0;
    for (int off = 0; off < nbytes;) {
        uint32_t cp;
        int l = utf8_dec(s + off, nbytes - off, &cp);
        c[n].cp = cp;
        c[n].off = off;
        c[n].cls = cls(cp);
        n++;
        off += l;
    }
    c[n].off = nbytes;
    int w = 0;
    for (int i = 0; i < n && w < max;) {
        int j = pretok_match(c, n, i);
        w += bpe_piece(t, s + c[i].off, c[j].off - c[i].off, out + w, max - w);
        i = j;
    }
    free(c);
    return w;
}

int ik_tok_encode(const ik_tokenizer *t, const char *text, int parse_special, int *out, int max) {
    const unsigned char *s = (const unsigned char *)text;
    int n = (int)strlen(text);
    int w = 0, seg = 0;
    for (int i = 0; i < n && w < max;) {
        int matched = -1;
        if (parse_special && s[i] == '<') {
            int best_len = 0;
            for (int k = 0; k < t->n_added; k++) {
                int L = t->added[k].len;
                if (L > best_len && i + L <= n && memcmp(s + i, t->added[k].str, L) == 0) {
                    best_len = L;
                    matched = k;
                }
            }
        }
        if (matched >= 0) {
            w += encode_plain(t, s + seg, i - seg, out + w, max - w);
            if (w < max) out[w++] = t->added[matched].id;
            i += t->added[matched].len;
            seg = i;
        } else {
            i++;
        }
    }
    if (w < max) w += encode_plain(t, s + seg, n - seg, out + w, max - w);
    return w;
}
