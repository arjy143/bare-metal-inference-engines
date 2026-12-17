// Minimal JSON parser (enough for config.json and safetensors headers).
#pragma once
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jnode {
    jtype type;
    char *key;            // for object members
    char *str;
    double num;
    int boolean;
    struct jnode *child;  // first child (arrays/objects)
    struct jnode *next;   // next sibling
} jnode;

typedef struct {
    const char *s;
    const char *end;
} jparser;

static void j_ws(jparser *p) {
    while (p->s < p->end && isspace((unsigned char)*p->s)) p->s++;
}

static jnode *j_new(jtype t) {
    jnode *n = calloc(1, sizeof(jnode));
    n->type = t;
    return n;
}

static char *j_parse_str(jparser *p) {
    // assumes *p->s == '"'
    p->s++;
    size_t cap = 64, len = 0;
    char *out = malloc(cap);
    while (p->s < p->end && *p->s != '"') {
        char ch = *p->s++;
        if (ch == '\\' && p->s < p->end) {
            char e = *p->s++;
            switch (e) {
            case 'n': ch = '\n'; break;
            case 't': ch = '\t'; break;
            case 'r': ch = '\r'; break;
            case 'b': ch = '\b'; break;
            case 'f': ch = '\f'; break;
            case 'u': {
                unsigned cp = 0;
                for (int i = 0; i < 4 && p->s < p->end; i++) {
                    char h = *p->s++;
                    cp = cp * 16 + (isdigit((unsigned char)h) ? h - '0' : (tolower((unsigned char)h) - 'a' + 10));
                }
                if (cp >= 0xD800 && cp < 0xDC00 && p->s + 6 <= p->end && p->s[0] == '\\' && p->s[1] == 'u') {
                    unsigned lo = 0;
                    for (int i = 2; i < 6; i++) {
                        char h = p->s[i];
                        lo = lo * 16 + (isdigit((unsigned char)h) ? h - '0' : (tolower((unsigned char)h) - 'a' + 10));
                    }
                    if (lo >= 0xDC00 && lo < 0xE000) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p->s += 6;
                    }
                }
                char tmp[4];
                int n = 0;
                if (cp < 0x80) tmp[n++] = (char)cp;
                else if (cp < 0x800) { tmp[n++] = (char)(0xC0 | (cp >> 6)); tmp[n++] = (char)(0x80 | (cp & 63)); }
                else if (cp < 0x10000) { tmp[n++] = (char)(0xE0 | (cp >> 12)); tmp[n++] = (char)(0x80 | ((cp >> 6) & 63)); tmp[n++] = (char)(0x80 | (cp & 63)); }
                else { tmp[n++] = (char)(0xF0 | (cp >> 18)); tmp[n++] = (char)(0x80 | ((cp >> 12) & 63)); tmp[n++] = (char)(0x80 | ((cp >> 6) & 63)); tmp[n++] = (char)(0x80 | (cp & 63)); }
                for (int i = 0; i < n; i++) {
                    if (len + 1 >= cap) out = realloc(out, cap *= 2);
                    out[len++] = tmp[i];
                }
                continue;
            }
            default: ch = e;
            }
        }
        if (len + 1 >= cap) out = realloc(out, cap *= 2);
        out[len++] = ch;
    }
    p->s++; // closing quote
    out[len] = 0;
    return out;
}

static jnode *j_parse_val(jparser *p) {
    j_ws(p);
    if (p->s >= p->end) return NULL;
    char c = *p->s;
    if (c == '{' || c == '[') {
        int obj = c == '{';
        jnode *n = j_new(obj ? J_OBJ : J_ARR);
        p->s++;
        jnode **tail = &n->child;
        for (;;) {
            j_ws(p);
            if (p->s < p->end && (*p->s == '}' || *p->s == ']')) {
                p->s++;
                break;
            }
            char *key = NULL;
            if (obj) {
                if (*p->s != '"') return n;
                key = j_parse_str(p);
                j_ws(p);
                if (*p->s == ':') p->s++;
            }
            jnode *v = j_parse_val(p);
            if (!v) return n;
            v->key = key;
            *tail = v;
            tail = &v->next;
            j_ws(p);
            if (p->s < p->end && *p->s == ',') p->s++;
        }
        return n;
    }
    if (c == '"') {
        jnode *n = j_new(J_STR);
        n->str = j_parse_str(p);
        return n;
    }
    if (!strncmp(p->s, "true", 4)) { p->s += 4; jnode *n = j_new(J_BOOL); n->boolean = 1; return n; }
    if (!strncmp(p->s, "false", 5)) { p->s += 5; jnode *n = j_new(J_BOOL); return n; }
    if (!strncmp(p->s, "null", 4)) { p->s += 4; return j_new(J_NULL); }
    char *endp;
    double v = strtod(p->s, &endp);
    if (endp == p->s) return NULL;
    p->s = endp;
    jnode *n = j_new(J_NUM);
    n->num = v;
    return n;
}

static jnode *j_parse(const char *s, size_t n) {
    jparser p = {s, s + n};
    return j_parse_val(&p);
}

static jnode *j_get(const jnode *obj, const char *key) {
    if (!obj || obj->type != J_OBJ) return NULL;
    for (jnode *c = obj->child; c; c = c->next)
        if (c->key && !strcmp(c->key, key)) return c;
    return NULL;
}

static double j_num(const jnode *n, double def) { return (n && n->type == J_NUM) ? n->num : (n && n->type == J_BOOL ? n->boolean : def); }

static int j_len(const jnode *n) {
    int k = 0;
    if (n)
        for (jnode *c = n->child; c; c = c->next) k++;
    return k;
}

static jnode *j_at(const jnode *n, int i) {
    if (!n) return NULL;
    jnode *c = n->child;
    while (c && i-- > 0) c = c->next;
    return c;
}

static void j_free(jnode *n) {
    while (n) {
        jnode *next = n->next;
        j_free(n->child);
        free(n->key);
        free(n->str);
        free(n);
        n = next;
    }
}

static const char *j_str(const jnode *n, const char *def) { return (n && n->type == J_STR) ? n->str : def; }

static char *j_read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
    fclose(f);
    buf[n] = 0;
    if (len) *len = n;
    return buf;
}
