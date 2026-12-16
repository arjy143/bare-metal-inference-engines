// OpenAI-compatible HTTP server for IK (`ik serve`).
//
//   POST /v1/chat/completions   (stream and non-stream, tools / tool_calls)
//   GET  /v1/models, /health
//
// The Qwen3.5 chat template (incl. tool definitions, XML tool calls and tool
// responses) is rendered here in C, and the model's <think> / <tool_call>
// output is parsed back into OpenAI fields. Processed prompt prefixes are
// reused across requests: requests that extend the previous conversation
// continue from the live state, others resume from a state snapshot, and two
// independent engine slots keep a harness's side requests (titles, summaries)
// from evicting the main conversation.
#define _GNU_SOURCE
#include "server.h"
#include "../tools/json.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdarg.h>
#include <sys/socket.h>
#include <unistd.h>

// ============================================================================
// string builder
// ============================================================================
typedef struct {
    char *s;
    size_t n, cap;
} sb_t;

static void sb_put(sb_t *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2 + 256;
        b->s = realloc(b->s, b->cap);
    }
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}
static void sb_cat(sb_t *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_printf(sb_t *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_printf(sb_t *b, const char *fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (k < (int)sizeof tmp) {
        sb_put(b, tmp, k);
        return;
    }
    char *big = malloc(k + 1);
    va_start(ap, fmt);
    vsnprintf(big, k + 1, fmt, ap);
    va_end(ap);
    sb_put(b, big, k);
    free(big);
}
static void sb_free(sb_t *b) {
    free(b->s);
    memset(b, 0, sizeof *b);
}

// JSON string literal (Python json.dumps(ensure_ascii=False) escaping)
static void sb_json_str(sb_t *b, const char *s, size_t n) {
    sb_put(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': sb_put(b, "\\\"", 2); break;
        case '\\': sb_put(b, "\\\\", 2); break;
        case '\n': sb_put(b, "\\n", 2); break;
        case '\r': sb_put(b, "\\r", 2); break;
        case '\t': sb_put(b, "\\t", 2); break;
        case '\b': sb_put(b, "\\b", 2); break;
        case '\f': sb_put(b, "\\f", 2); break;
        default:
            if (c < 0x20) sb_printf(b, "\\u%04x", c);
            else sb_put(b, (const char *)&c, 1);
        }
    }
    sb_put(b, "\"", 1);
}
static void sb_json_cstr(sb_t *b, const char *s) { sb_json_str(b, s, strlen(s)); }

static void fmt_number(sb_t *b, double v) {
    if (v == floor(v) && fabs(v) < 9e15) {
        sb_printf(b, "%lld", (long long)v);
        return;
    }
    char tmp[64];
    for (int prec = 1; prec <= 17; prec++) {
        snprintf(tmp, sizeof tmp, "%.*g", prec, v);
        if (strtod(tmp, NULL) == v) break;
    }
    sb_cat(b, tmp);
}

// json.dumps(x) with default separators (", ", ": ") — matches HF's tojson
static void tojson(sb_t *b, const jnode *n, int compact) {
    if (!n) {
        sb_cat(b, "null");
        return;
    }
    const char *comma = compact ? "," : ", ", *colon = compact ? ":" : ": ";
    switch (n->type) {
    case J_NULL: sb_cat(b, "null"); break;
    case J_BOOL: sb_cat(b, n->boolean ? "true" : "false"); break;
    case J_NUM: fmt_number(b, n->num); break;
    case J_STR: sb_json_cstr(b, n->str); break;
    case J_ARR:
        sb_cat(b, "[");
        for (jnode *c = n->child; c; c = c->next) {
            tojson(b, c, compact);
            if (c->next) sb_cat(b, comma);
        }
        sb_cat(b, "]");
        break;
    case J_OBJ:
        sb_cat(b, "{");
        for (jnode *c = n->child; c; c = c->next) {
            sb_json_cstr(b, c->key);
            sb_cat(b, colon);
            tojson(b, c, compact);
            if (c->next) sb_cat(b, comma);
        }
        sb_cat(b, "}");
        break;
    }
}

// ============================================================================
// Qwen3.5 chat template
// ============================================================================
static int is_space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' || c == '\f'; }

// Python str.strip() into a new string
static char *strip_dup(const char *s, size_t n) {
    size_t a = 0, z = n;
    while (a < z && is_space(s[a])) a++;
    while (z > a && is_space(s[z - 1])) z--;
    char *r = malloc(z - a + 1);
    memcpy(r, s + a, z - a);
    r[z - a] = 0;
    return r;
}

// render_content(): string, or array of {type: text, text}; trimmed
static char *render_content(const jnode *c) {
    sb_t b = {0};
    sb_cat(&b, "");
    if (c && c->type == J_STR) sb_cat(&b, c->str);
    else if (c && c->type == J_ARR) {
        for (jnode *it = c->child; it; it = it->next) {
            const char *t = j_str(j_get(it, "text"), NULL);
            if (t) sb_cat(&b, t);
        }
    }
    char *r = strip_dup(b.s, b.n);
    sb_free(&b);
    return r;
}

static int starts_with(const char *s, const char *p) { return strncmp(s, p, strlen(p)) == 0; }
static int ends_with(const char *s, const char *p) {
    size_t n = strlen(s), m = strlen(p);
    return n >= m && memcmp(s + n - m, p, m) == 0;
}

static const char *TOOLS_INSTRUCTIONS =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- "
    "Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

// Jinja `value | string` for tool-call argument values
static void arg_value(sb_t *b, const jnode *v) {
    if (!v) return;
    switch (v->type) {
    case J_STR: sb_cat(b, v->str); break;
    case J_NUM: fmt_number(b, v->num); break;
    case J_BOOL: sb_cat(b, v->boolean ? "True" : "False"); break;
    case J_NULL: sb_cat(b, "None"); break;
    default: tojson(b, v, 0);
    }
}

// Renders messages (+tools) with the generation prompt. Returns NULL and sets
// *err on invalid input. *sys_end receives the byte length of the system block.
static char *render_chat(const jnode *messages, const jnode *tools, int enable_thinking, const char **err,
                         size_t *sys_end) {
    sb_t b = {0};
    sb_cat(&b, "");
    int nmsg = j_len(messages);
    if (!messages || messages->type != J_ARR || nmsg == 0) {
        *err = "messages must be a non-empty array";
        return NULL;
    }
    const jnode *m0 = j_at(messages, 0);
    const int has_sys = !strcmp(j_str(j_get(m0, "role"), ""), "system");
    if (tools && tools->type == J_ARR && j_len(tools) > 0) {
        sb_cat(&b, "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (jnode *t = tools->child; t; t = t->next) {
            sb_cat(&b, "\n");
            tojson(&b, t, 0);
        }
        sb_cat(&b, "\n</tools>");
        sb_cat(&b, TOOLS_INSTRUCTIONS);
        if (has_sys) {
            char *c = render_content(j_get(m0, "content"));
            if (*c) {
                sb_cat(&b, "\n\n");
                sb_cat(&b, c);
            }
            free(c);
        }
        sb_cat(&b, "<|im_end|>\n");
    } else if (has_sys) {
        char *c = render_content(j_get(m0, "content"));
        sb_cat(&b, "<|im_start|>system\n");
        sb_cat(&b, c);
        sb_cat(&b, "<|im_end|>\n");
        free(c);
    }
    *sys_end = b.n;
    // last real user query (not a pure tool response)
    int last_query = -1;
    for (int i = nmsg - 1; i >= 0; i--) {
        const jnode *m = j_at(messages, i);
        if (strcmp(j_str(j_get(m, "role"), ""), "user")) continue;
        char *c = render_content(j_get(m, "content"));
        int tool_only = starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>");
        free(c);
        if (!tool_only) {
            last_query = i;
            break;
        }
    }
    if (last_query < 0) {
        *err = "no user query found in messages";
        sb_free(&b);
        return NULL;
    }
    for (int i = 0; i < nmsg; i++) {
        const jnode *m = j_at(messages, i);
        const char *role = j_str(j_get(m, "role"), "");
        char *content = render_content(j_get(m, "content"));
        if (!strcmp(role, "system")) {
            if (i != 0) {
                *err = "system message must be at the beginning";
                free(content);
                sb_free(&b);
                return NULL;
            }
        } else if (!strcmp(role, "user")) {
            sb_cat(&b, "<|im_start|>user\n");
            sb_cat(&b, content);
            sb_cat(&b, "<|im_end|>\n");
        } else if (!strcmp(role, "assistant")) {
            char *reasoning = NULL;
            const char *rc = j_str(j_get(m, "reasoning_content"), NULL);
            if (!rc) rc = j_str(j_get(m, "reasoning"), NULL);
            if (rc) reasoning = strip_dup(rc, strlen(rc));
            else {
                char *te = strstr(content, "</think>");
                if (te) {
                    // reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
                    size_t L = te - content;
                    while (L > 0 && content[L - 1] == '\n') L--;
                    const char *st = content, *q;
                    for (q = content; (q = strstr(q, "<think>")) && q < content + L; q += 7) st = q + 7;
                    while (st < content + L && *st == '\n') st++;
                    reasoning = strip_dup(st, content + L - st);
                    // content = content.split('</think>')[-1].lstrip('\n')
                    const char *last = te, *q2 = te;
                    while ((q2 = strstr(q2 + 8, "</think>"))) last = q2;
                    const char *after = last + 8;
                    while (*after == '\n') after++;
                    char *nc = strdup(after);
                    free(content);
                    content = nc;
                } else {
                    reasoning = strdup("");
                }
            }
            if (i > last_query) {
                sb_cat(&b, "<|im_start|>assistant\n<think>\n");
                sb_cat(&b, reasoning);
                sb_cat(&b, "\n</think>\n\n");
                sb_cat(&b, content);
            } else {
                sb_cat(&b, "<|im_start|>assistant\n");
                sb_cat(&b, content);
            }
            free(reasoning);
            const jnode *tcs = j_get(m, "tool_calls");
            if (tcs && tcs->type == J_ARR) {
                int first = 1;
                for (jnode *tc = tcs->child; tc; tc = tc->next) {
                    const jnode *f = j_get(tc, "function");
                    if (!f) f = tc;
                    const char *name = j_str(j_get(f, "name"), "");
                    if (first) {
                        char *ct = strip_dup(content, strlen(content));
                        sb_cat(&b, *ct ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
                        free(ct);
                    } else {
                        sb_cat(&b, "\n<tool_call>\n<function=");
                    }
                    first = 0;
                    sb_cat(&b, name);
                    sb_cat(&b, ">\n");
                    const jnode *args = j_get(f, "arguments");
                    jnode *parsed = NULL;
                    if (args && args->type == J_STR) {
                        parsed = j_parse(args->str, strlen(args->str));
                        args = parsed;
                    }
                    if (args && args->type == J_OBJ) {
                        for (jnode *a = args->child; a; a = a->next) {
                            sb_cat(&b, "<parameter=");
                            sb_cat(&b, a->key);
                            sb_cat(&b, ">\n");
                            arg_value(&b, a);
                            sb_cat(&b, "\n</parameter>\n");
                        }
                    }
                    j_free(parsed);
                    sb_cat(&b, "</function>\n</tool_call>");
                }
            }
            sb_cat(&b, "<|im_end|>\n");
        } else if (!strcmp(role, "tool")) {
            const char *prev = i > 0 ? j_str(j_get(j_at(messages, i - 1), "role"), "") : "";
            const char *next = i + 1 < nmsg ? j_str(j_get(j_at(messages, i + 1), "role"), "") : NULL;
            if (strcmp(prev, "tool")) sb_cat(&b, "<|im_start|>user");
            sb_cat(&b, "\n<tool_response>\n");
            sb_cat(&b, content);
            sb_cat(&b, "\n</tool_response>");
            if (!next || strcmp(next, "tool")) sb_cat(&b, "<|im_end|>\n");
        } else {
            *err = "unexpected message role";
            free(content);
            sb_free(&b);
            return NULL;
        }
        free(content);
    }
    sb_cat(&b, "<|im_start|>assistant\n");
    sb_cat(&b, enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
    return b.s;
}

// ============================================================================
// output parsing: reasoning / content / tool calls
// ============================================================================
typedef struct {
    char *name;
    char *args; // JSON object text
} tool_call_t;

typedef struct {
    char *reasoning, *content;
    tool_call_t calls[32];
    int ncalls;
} parsed_out_t;

static const jnode *find_tool_schema_type(const jnode *tools, const char *fname, const char *param) {
    if (!tools) return NULL;
    for (jnode *t = tools->child; t; t = t->next) {
        const jnode *f = j_get(t, "function");
        if (!f || strcmp(j_str(j_get(f, "name"), ""), fname)) continue;
        const jnode *props = j_get(j_get(f, "parameters"), "properties");
        const jnode *p = j_get(props, param);
        return p ? j_get(p, "type") : NULL;
    }
    return NULL;
}

static int type_is(const jnode *t, const char *name) {
    if (!t) return 0;
    if (t->type == J_STR) return !strcmp(t->str, name);
    if (t->type == J_ARR)
        for (jnode *c = t->child; c; c = c->next)
            if (c->type == J_STR && !strcmp(c->str, name)) return 1;
    return 0;
}

// emit one argument value typed according to the tool's JSON schema
static void typed_value(sb_t *b, const char *v, const jnode *type) {
    char *end;
    if (type_is(type, "integer") || type_is(type, "number")) {
        double d = strtod(v, &end);
        if (*v && !*end) {
            fmt_number(b, d);
            return;
        }
    }
    if (type_is(type, "boolean")) {
        if (!strcasecmp(v, "true") || !strcasecmp(v, "false")) {
            sb_cat(b, !strcasecmp(v, "true") ? "true" : "false");
            return;
        }
    }
    if (type_is(type, "object") || type_is(type, "array") || (!type && (*v == '{' || *v == '['))) {
        jnode *j = j_parse(v, strlen(v));
        if (j && (j->type == J_OBJ || j->type == J_ARR)) {
            tojson(b, j, 1);
            j_free(j);
            return;
        }
        j_free(j);
    }
    if (type_is(type, "null") && !strcmp(v, "null")) {
        sb_cat(b, "null");
        return;
    }
    sb_json_cstr(b, v);
}

static char *dup_range(const char *a, const char *z) {
    char *r = malloc(z - a + 1);
    memcpy(r, a, z - a);
    r[z - a] = 0;
    return r;
}

static void parse_output(const char *text, int thinking, const jnode *tools, parsed_out_t *o) {
    memset(o, 0, sizeof *o);
    const char *body = text;
    if (thinking) {
        const char *te = strstr(text, "</think>");
        if (te) {
            o->reasoning = strip_dup(text, te - text);
            body = te + 8;
        } else { // never closed: everything is reasoning
            o->reasoning = strip_dup(text, strlen(text));
            body = text + strlen(text);
        }
    }
    const char *tc = strstr(body, "<tool_call>");
    o->content = strip_dup(body, tc ? (size_t)(tc - body) : strlen(body));
    while (tc && o->ncalls < 32) {
        const char *end = strstr(tc, "</tool_call>");
        const char *lim = end ? end : tc + strlen(tc);
        const char *fn = strstr(tc, "<function=");
        if (!fn || fn > lim) break;
        fn += 10;
        const char *fe = strchr(fn, '>');
        if (!fe || fe > lim) break;
        tool_call_t *call = &o->calls[o->ncalls++];
        call->name = strip_dup(fn, fe - fn);
        sb_t a = {0};
        sb_cat(&a, "{");
        int first = 1;
        const char *p = fe + 1;
        for (;;) {
            const char *ps = strstr(p, "<parameter=");
            if (!ps || ps > lim) break;
            ps += 11;
            const char *pe = strchr(ps, '>');
            if (!pe || pe > lim) break;
            char *pname = strip_dup(ps, pe - ps);
            const char *vs = pe + 1;
            const char *ve = strstr(vs, "</parameter>");
            const char *next_param = strstr(vs, "<parameter=");
            if (!ve || ve > lim || (next_param && next_param < ve)) ve = next_param && next_param < lim ? next_param : lim;
            // strip exactly one leading and trailing newline
            if (vs < ve && *vs == '\n') vs++;
            if (ve > vs && ve[-1] == '\n') ve--;
            char *val = dup_range(vs, ve);
            if (!first) sb_cat(&a, ",");
            first = 0;
            sb_json_cstr(&a, pname);
            sb_cat(&a, ":");
            typed_value(&a, val, find_tool_schema_type(tools, call->name, pname));
            free(pname);
            free(val);
            p = ve;
        }
        sb_cat(&a, "}");
        call->args = a.s;
        tc = end ? strstr(end, "<tool_call>") : NULL;
    }
}

static void free_parsed(parsed_out_t *o) {
    free(o->reasoning);
    free(o->content);
    for (int i = 0; i < o->ncalls; i++) {
        free(o->calls[i].name);
        free(o->calls[i].args);
    }
}

// ============================================================================
// HTTP
// ============================================================================
static int send_all(int fd, const char *s, size_t n) {
    while (n) {
        ssize_t w = send(fd, s, n, MSG_NOSIGNAL);
        if (w <= 0) return -1;
        s += w;
        n -= w;
    }
    return 0;
}

static void http_reply(int fd, int code, const char *ctype, const char *body, size_t n) {
    char hdr[512];
    const char *reason = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Error";
    int k = snprintf(hdr, sizeof hdr,
                     "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nAccess-Control-Allow-Origin: *\r\n"
                     "Connection: close\r\n\r\n",
                     code, reason, ctype, n);
    send_all(fd, hdr, k);
    send_all(fd, body, n);
}

static void http_error(int fd, int code, const char *msg) {
    sb_t b = {0};
    sb_cat(&b, "{\"error\":{\"message\":");
    sb_json_cstr(&b, msg);
    sb_printf(&b, ",\"type\":\"%s\"}}", code == 400 ? "invalid_request_error" : "server_error");
    http_reply(fd, code, "application/json", b.s, b.n);
    sb_free(&b);
}

typedef struct {
    char method[16];
    char path[512];
    char *body;
    size_t body_len;
} http_req;

static const char *hdr_val(const char *hdrs, const char *name) {
    size_t n = strlen(name);
    for (const char *p = hdrs; p && *p; p = strstr(p, "\r\n") ? strstr(p, "\r\n") + 2 : NULL) {
        if (!strncasecmp(p, name, n) && p[n] == ':') {
            p += n + 1;
            while (*p == ' ') p++;
            return p;
        }
        if (p[0] == '\r' && p[1] == '\n') break;
    }
    return NULL;
}

static int read_request(int fd, http_req *r) {
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap + 1);
    char *he = NULL;
    while (!he) {
        if (len == cap) {
            free(buf);
            return -1;
        }
        ssize_t k = recv(fd, buf + len, cap - len, 0);
        if (k <= 0) {
            free(buf);
            return -1;
        }
        len += k;
        buf[len] = 0;
        he = strstr(buf, "\r\n\r\n");
    }
    *he = 0;
    sscanf(buf, "%15s %511s", r->method, r->path);
    char *hdrs = strstr(buf, "\r\n");
    hdrs = hdrs ? hdrs + 2 : he;
    const char *cl = hdr_val(hdrs, "Content-Length");
    const char *te = hdr_val(hdrs, "Transfer-Encoding");
    const char *ex = hdr_val(hdrs, "Expect");
    if (ex && !strncasecmp(ex, "100-continue", 12)) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    size_t have = len - (he + 4 - buf);
    sb_t body = {0};
    sb_put(&body, he + 4, have);
    if (te && !strncasecmp(te, "chunked", 7)) {
        // read until the terminating chunk, then decode
        while (!strstr(body.s ? body.s : "", "\r\n0\r\n\r\n") && !(body.n >= 5 && !memcmp(body.s, "0\r\n\r\n", 5))) {
            char tmp[65536];
            ssize_t k = recv(fd, tmp, sizeof tmp, 0);
            if (k <= 0) break;
            sb_put(&body, tmp, k);
        }
        sb_t dec = {0};
        sb_cat(&dec, "");
        const char *p = body.s, *end = body.s + body.n;
        while (p < end) {
            size_t sz = strtoul(p, NULL, 16);
            const char *nl = strstr(p, "\r\n");
            if (!nl || sz == 0) break;
            p = nl + 2;
            if (p + sz > end) break;
            sb_put(&dec, p, sz);
            p += sz + 2;
        }
        sb_free(&body);
        body = dec;
    } else if (cl) {
        size_t want = strtoul(cl, NULL, 10);
        while (body.n < want) {
            char tmp[65536];
            ssize_t k = recv(fd, tmp, IK_MIN(sizeof tmp, want - body.n), 0);
            if (k <= 0) break;
            sb_put(&body, tmp, k);
        }
    }
    free(buf);
    r->body = body.s ? body.s : strdup("");
    r->body_len = body.n;
    return 0;
}

// ============================================================================
// server state
// ============================================================================
#define NSNAP 4

typedef struct {
    ik_state *st;
    ik_engine *e;
    ik_snapshot *snap[NSNAP];
    uint64_t snap_used[NSNAP];
    uint64_t used;
} slot_t;

typedef struct {
    const ik_model *model;
    const ik_tokenizer *tok;
    ik_pool *pool;
    ik_serve_opts o;
    slot_t slots[2];
    int nslots;
    uint64_t clock;
    int im_end, endoftext;
} server_t;

static void slot_add_snapshot(server_t *S, slot_t *sl) {
    const int pos = ik_engine_pos(sl->e);
    int *hist = malloc(sizeof(int) * (pos + 1));
    ik_engine_history(sl->e, hist, pos);
    for (int i = 0; i < NSNAP; i++) // same prefix already saved: just refresh it
        if (sl->snap[i] && ik_snapshot_pos(sl->snap[i]) == pos && ik_snapshot_usable(sl->e, sl->snap[i], hist, pos)) {
            sl->snap_used[i] = ++S->clock;
            free(hist);
            return;
        }
    free(hist);
    int victim = 0;
    for (int i = 0; i < NSNAP; i++) {
        if (!sl->snap[i]) {
            victim = i;
            break;
        }
        if (sl->snap_used[i] < sl->snap_used[victim]) victim = i;
    }
    ik_snapshot_free(sl->snap[victim]);
    sl->snap[victim] = ik_engine_snapshot(sl->e);
    sl->snap_used[victim] = ++S->clock;
}

// How many prompt tokens slot sl can reuse; *how: 0 none, 1 live, 2 snapshot (index in *si)
static int slot_reuse(const slot_t *sl, const int *P, int n, int *how, int *si) {
    *how = 0;
    int best = 0;
    const int hn = ik_engine_ntok(sl->e), pos = ik_engine_pos(sl->e);
    int *hist = malloc(sizeof(int) * (hn + 1));
    ik_engine_history(sl->e, hist, hn);
    // continue directly if the prompt extends the history (need >= 1 token to process)
    if (hn > 0 && hn <= n && !memcmp(hist, P, sizeof(int) * hn) && (n > pos)) {
        best = hn;
        *how = 1;
    }
    free(hist);
    for (int i = 0; i < NSNAP; i++) {
        const ik_snapshot *s = sl->snap[i];
        if (!s || ik_snapshot_pos(s) >= n) continue;
        if (ik_snapshot_pos(s) > best && ik_snapshot_usable(sl->e, s, P, n)) {
            best = ik_snapshot_pos(s);
            *how = 2;
            *si = i;
        }
    }
    return best;
}

// ============================================================================
// generation with streaming
// ============================================================================
typedef struct {
    server_t *S;
    int fd;
    int stream;
    int thinking;
    int failed;
    sb_t text;          // generated text so far
    size_t emitted;     // bytes of text already streamed
    int phase;          // 0 reasoning, 1 content, 2 tool call
    char **stops;
    int nstops;
    int stopped_by_string;
    const char *id, *model_name;
    long created;
    int ntok;
} gen_ctx;

static void send_chunk(gen_ctx *g, const char *delta_json, const char *finish) {
    if (g->failed) return;
    sb_t b = {0};
    sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g->id,
              g->created);
    sb_json_cstr(&b, g->model_name);
    sb_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":", delta_json);
    if (finish) sb_printf(&b, "\"%s\"", finish);
    else sb_cat(&b, "null");
    sb_cat(&b, "}]}\n\n");
    if (send_all(g->fd, b.s, b.n)) g->failed = 1;
    sb_free(&b);
}

static void stream_text(gen_ctx *g, const char *field, const char *s, size_t n) {
    if (!n) return;
    sb_t d = {0};
    sb_printf(&d, "{\"%s\":", field);
    sb_json_str(&d, s, n);
    sb_cat(&d, "}");
    send_chunk(g, d.s, NULL);
    sb_free(&d);
}

// length of the longest suffix of s[0..n) that is a proper prefix of tag
static size_t partial_tag(const char *s, size_t n, const char *tag) {
    size_t t = strlen(tag);
    for (size_t k = IK_MIN(n, t - 1); k > 0; k--)
        if (!memcmp(s + n - k, tag, k)) return k;
    return 0;
}

// do not split UTF-8 sequences: end of the last complete character
static size_t utf8_safe(const char *s, size_t n) {
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) {
        i--;
        back++;
    }
    if (i == 0) return n;
    unsigned char c = (unsigned char)s[i - 1];
    int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    return (need == back + 1) ? n : i - 1;
}

static void stream_progress(gen_ctx *g, int final) {
    for (;;) {
        const char *s = g->text.s + g->emitted;
        size_t n = g->text.n - g->emitted;
        if (g->phase == 0) {
            const char *te = memmem(s, n, "</think>", 8);
            if (te) {
                stream_text(g, "reasoning_content", s, te - s);
                g->emitted += (te - s) + 8;
                while (g->emitted < g->text.n && g->text.s[g->emitted] == '\n') g->emitted++;
                g->phase = 1;
                continue;
            }
            size_t keep = final ? 0 : partial_tag(s, n, "</think>");
            size_t out = utf8_safe(s, n - keep);
            stream_text(g, "reasoning_content", s, out);
            g->emitted += out;
            return;
        }
        if (g->phase == 1) {
            const char *tc = memmem(s, n, "<tool_call>", 11);
            if (tc) {
                size_t m = tc - s;
                while (m > 0 && is_space(s[m - 1])) m--; // trailing space before the call
                stream_text(g, "content", s, m);
                g->emitted = g->text.n;
                g->phase = 2;
                return;
            }
            size_t keep = final ? 0 : partial_tag(s, n, "<tool_call>");
            if (!final) // hold back trailing whitespace (it may precede a tool call)
                while (keep < n && is_space(s[n - keep - 1])) keep++;
            size_t out = utf8_safe(s, n - keep);
            stream_text(g, "content", s, out);
            g->emitted += out;
            return;
        }
        return; // phase 2: tool calls are sent at the end
    }
}

static int on_token(int t, void *u) {
    gen_ctx *g = u;
    int len;
    const char *piece = ik_tok_piece(g->S->tok, t, &len);
    if (!ik_tok_is_special(g->S->tok, t)) sb_put(&g->text, piece, len);
    g->ntok++;
    for (int i = 0; i < g->nstops; i++) {
        char *hit = g->text.s ? strstr(g->text.s + (g->emitted > 64 ? g->emitted - 64 : 0), g->stops[i]) : NULL;
        if (hit) {
            g->text.n = hit - g->text.s;
            g->text.s[g->text.n] = 0;
            g->stopped_by_string = 1;
            return 1;
        }
    }
    if (g->stream) {
        stream_progress(g, 0);
        if (g->failed) return 1; // client went away
    }
    return 0;
}

typedef struct {
    server_t *S;
    slot_t *sl;
    int take;
} prefill_hook;

static void on_prefill(void *u) {
    prefill_hook *h = u;
    if (h->take) slot_add_snapshot(h->S, h->sl);
}

static void handle_chat(server_t *S, int fd, const char *body, size_t blen) {
    jnode *req = j_parse(body, blen);
    if (!req || req->type != J_OBJ) {
        http_error(fd, 400, "invalid JSON body");
        j_free(req);
        return;
    }
    const jnode *messages = j_get(req, "messages");
    const jnode *tools = j_get(req, "tools");
    const jnode *tool_choice = j_get(req, "tool_choice");
    if (tool_choice && tool_choice->type == J_STR && !strcmp(tool_choice->str, "none")) tools = NULL;
    int thinking = S->o.think;
    const jnode *kw = j_get(req, "chat_template_kwargs");
    if (j_get(kw, "enable_thinking")) thinking = (int)j_num(j_get(kw, "enable_thinking"), thinking);
    if (j_get(req, "enable_thinking")) thinking = (int)j_num(j_get(req, "enable_thinking"), thinking);
    const char *err = NULL;
    size_t sys_end = 0;
    char *prompt = render_chat(messages, tools, thinking, &err, &sys_end);
    if (!prompt) {
        http_error(fd, 400, err);
        j_free(req);
        return;
    }
    const int stream = (int)j_num(j_get(req, "stream"), 0);
    // tokenise; the system block separately so we know where it ends
    const size_t plen = strlen(prompt);
    int *P = malloc(sizeof(int) * (plen + 16));
    char save = prompt[sys_end];
    prompt[sys_end] = 0;
    int nsys = ik_tok_encode(S->tok, prompt, 1, P, (int)plen + 16);
    prompt[sys_end] = save;
    int n = nsys + ik_tok_encode(S->tok, prompt + sys_end, 1, P + nsys, (int)plen + 16 - nsys);

    // sampling parameters (Qwen's recommendations as defaults)
    ik_gen_params gp = {0};
    const int max_ctx = S->o.ctx;
    int max_new = (int)j_num(j_get(req, "max_completion_tokens"), j_num(j_get(req, "max_tokens"), S->o.max_tokens));
    const int room = max_ctx - n - IK_MAX_VERIFY - 2;
    if (room < 1) {
        http_error(fd, 400, "prompt exceeds the context size (start ik serve with a larger -c)");
        free(P);
        free(prompt);
        j_free(req);
        return;
    }
    if (max_new <= 0 || max_new > room) max_new = room;
    gp.max_new = max_new;
    gp.spec_k = S->o.spec_k;
    gp.draft_vocab = S->o.draft_vocab;
    gp.adaptive = 1;
    float temp = (float)j_num(j_get(req, "temperature"), thinking ? 0.6 : 0.7);
    float top_p = (float)j_num(j_get(req, "top_p"), thinking ? 0.95 : 0.8);
    int top_k = (int)j_num(j_get(req, "top_k"), 20);
    uint64_t seed = (uint64_t)j_num(j_get(req, "seed"), (double)(time(NULL) ^ S->clock));
    ik_sampler_init(&gp.sampler, temp, top_k, top_p, seed);
    gp.sampler.min_p = (float)j_num(j_get(req, "min_p"), 0);
    gp.stop_ids[gp.n_stop++] = S->im_end;
    if (S->endoftext >= 0) gp.stop_ids[gp.n_stop++] = S->endoftext;

    gen_ctx g = {0};
    g.S = S;
    g.fd = fd;
    g.stream = stream;
    g.thinking = thinking;
    g.phase = thinking ? 0 : 1;
    char *stops[8];
    const jnode *stop = j_get(req, "stop");
    if (stop && stop->type == J_STR) stops[g.nstops++] = stop->str;
    else if (stop && stop->type == J_ARR)
        for (jnode *s2 = stop->child; s2 && g.nstops < 8; s2 = s2->next)
            if (s2->type == J_STR && *s2->str) stops[g.nstops++] = s2->str;
    g.stops = stops;
    char id[48];
    snprintf(id, sizeof id, "chatcmpl-ik%lx%lx", (long)time(NULL), (long)++S->clock);
    g.id = id;
    g.model_name = S->o.model_name;
    g.created = time(NULL);

    // ---- choose slot & reuse processed prefix ----
    int best_slot = 0, best_reuse = -1, best_how = 0, best_si = 0;
    for (int k = 0; k < S->nslots; k++) {
        int how, si = 0;
        int r = slot_reuse(&S->slots[k], P, n, &how, &si);
        if (r > best_reuse || (r == best_reuse && S->slots[k].used < S->slots[best_slot].used)) {
            best_reuse = r;
            best_slot = k;
            best_how = how;
            best_si = si;
        }
    }
    if (best_reuse == 0) { // nothing reusable: take the least recently used slot
        best_slot = 0;
        for (int k = 1; k < S->nslots; k++)
            if (S->slots[k].used < S->slots[best_slot].used) best_slot = k;
        best_how = 0;
    }
    slot_t *sl = &S->slots[best_slot];
    sl->used = ++S->clock;
    double t0 = ik_time();
    int start = 0, reused = 0;
    if (best_how == 1) {
        start = ik_engine_ntok(sl->e);
    } else if (best_how == 2) {
        ik_engine_restore(sl->e, sl->snap[best_si]);
        sl->snap_used[best_si] = ++S->clock;
        start = ik_snapshot_pos(sl->snap[best_si]);
    }
    reused = start;
    if (best_how == 0) {
        ik_engine_reset(sl->e);
        if (nsys >= 64 && nsys < n) { // process the system block and keep a snapshot of it
            ik_engine_feed(sl->e, P, nsys, gp.spec_k > 0);
            slot_add_snapshot(S, sl);
            start = nsys;
        }
    }
    prefill_hook hook = {S, sl, n - start >= 16};
    gp.on_prefill = on_prefill;
    gp.hook_user = &hook;

    if (stream) {
        const char *hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                          "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if (send_all(fd, hdr, strlen(hdr))) g.failed = 1;
        send_chunk(&g, "{\"role\":\"assistant\",\"content\":\"\"}", NULL);
    }
    ik_gen_stats st;
    ik_engine_generate(sl->e, P + start, n - start, &gp, on_token, &g, &st);
    const double dt = ik_time() - t0;
    const int hit_length = st.n_gen >= gp.max_new && !g.stopped_by_string &&
                           ik_engine_last_token(sl->e) != S->im_end && ik_engine_last_token(sl->e) != S->endoftext;

    parsed_out_t po;
    parse_output(g.text.s ? g.text.s : "", thinking, tools, &po);
    const char *finish = po.ncalls ? "tool_calls" : hit_length ? "length" : "stop";
    if (stream) {
        stream_progress(&g, 1);
        if (po.ncalls) {
            sb_t d = {0};
            sb_cat(&d, "{\"tool_calls\":[");
            for (int i = 0; i < po.ncalls; i++) {
                sb_printf(&d, "%s{\"index\":%d,\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":",
                          i ? "," : "", i, id + 9, i);
                sb_json_cstr(&d, po.calls[i].name);
                sb_cat(&d, ",\"arguments\":");
                sb_json_cstr(&d, po.calls[i].args);
                sb_cat(&d, "}}");
            }
            sb_cat(&d, "]}");
            send_chunk(&g, d.s, NULL);
            sb_free(&d);
        }
        send_chunk(&g, "{}", finish);
        const jnode *so = j_get(req, "stream_options");
        if (j_num(j_get(so, "include_usage"), 0)) {
            sb_t b = {0};
            sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id,
                      g.created);
            sb_json_cstr(&b, g.model_name);
            sb_printf(&b, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\n",
                      n, st.n_gen, n + st.n_gen);
            if (!g.failed && send_all(fd, b.s, b.n)) g.failed = 1;
            sb_free(&b);
        }
        if (!g.failed) send_all(fd, "data: [DONE]\n\n", 14);
    } else {
        sb_t b = {0};
        sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", id, g.created);
        sb_json_cstr(&b, g.model_name);
        sb_cat(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (po.ncalls && !*po.content) sb_cat(&b, "null");
        else sb_json_cstr(&b, po.content);
        if (po.reasoning && *po.reasoning) {
            sb_cat(&b, ",\"reasoning_content\":");
            sb_json_cstr(&b, po.reasoning);
        }
        if (po.ncalls) {
            sb_cat(&b, ",\"tool_calls\":[");
            for (int i = 0; i < po.ncalls; i++) {
                sb_printf(&b, "%s{\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", i ? "," : "",
                          id + 9, i);
                sb_json_cstr(&b, po.calls[i].name);
                sb_cat(&b, ",\"arguments\":");
                sb_json_cstr(&b, po.calls[i].args);
                sb_cat(&b, "}}");
            }
            sb_cat(&b, "]");
        }
        sb_printf(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                      "\"total_tokens\":%d}}",
                  finish, n, st.n_gen, n + st.n_gen);
        http_reply(fd, 200, "application/json", b.s, b.n);
        sb_free(&b);
    }
    const double tp = dt - st.t_decode; // prompt time incl. a separately processed system block
    fprintf(stderr, "[%s] slot %d: prompt %d tok (reused %d, processed %d in %.1fs = %.1f tok/s), generated %d in %.1fs "
                    "(%.2f tok/s%s), finish=%s%s\n",
            id, best_slot, n, reused, n - reused, tp, (n - reused) / (tp > 0 ? tp : 1),
            st.n_gen, st.t_decode, st.n_gen > 1 ? (st.n_gen - 1) / st.t_decode : 0.0,
            st.n_drafted ? ", spec" : "", finish, g.failed ? " (client disconnected)" : "");
    free_parsed(&po);
    sb_free(&g.text);
    free(P);
    free(prompt);
    j_free(req);
}

// ============================================================================
// main loop
// ============================================================================
int ik_serve(const ik_model *model, const ik_tokenizer *tok, ik_pool *pool, const ik_serve_opts *opts) {
    signal(SIGPIPE, SIG_IGN);
    server_t S = {0};
    S.model = model;
    S.tok = tok;
    S.pool = pool;
    S.o = *opts;
    S.im_end = ik_tok_find(tok, "<|im_end|>");
    S.endoftext = ik_tok_find(tok, "<|endoftext|>");
    IK_CHECK(S.im_end >= 0, "tokenizer has no <|im_end|>");
    S.nslots = IK_MAX(1, IK_MIN(2, opts->slots));
    for (int k = 0; k < S.nslots; k++) {
        S.slots[k].st = ik_state_create(model, pool, opts->ctx);
        S.slots[k].st->experts_used = opts->experts;
        S.slots[k].e = ik_engine_create(S.slots[k].st);
    }
    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)opts->port);
    if (inet_pton(AF_INET, opts->host, &addr.sin_addr) != 1) IK_DIE("bad host address %s", opts->host);
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 16)) {
        perror("bind/listen");
        return 1;
    }
    fprintf(stderr, "ik serve: listening on http://%s:%d/v1  (model \"%s\", context %d, %d slot%s, thinking %s)\n",
            opts->host, opts->port, opts->model_name, opts->ctx, S.nslots, S.nslots > 1 ? "s" : "",
            opts->think ? "on" : "off");
    for (;;) {
        ik_pool_sleep(pool);
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) continue;
        http_req r = {0};
        if (read_request(fd, &r) == 0) {
            if (!strcmp(r.method, "OPTIONS")) {
                const char *h = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: "
                                "GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\n\r\n";
                send_all(fd, h, strlen(h));
            } else if (!strcmp(r.method, "GET") && (!strcmp(r.path, "/v1/models") || !strcmp(r.path, "/models"))) {
                sb_t b = {0};
                sb_cat(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
                sb_json_cstr(&b, opts->model_name);
                sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"ik\",\"max_model_len\":%d}]}",
                          (long)time(NULL), opts->ctx);
                http_reply(fd, 200, "application/json", b.s, b.n);
                sb_free(&b);
            } else if (!strcmp(r.method, "GET") && !strcmp(r.path, "/health")) {
                http_reply(fd, 200, "application/json", "{\"status\":\"ok\"}", 15);
            } else if (!strcmp(r.method, "POST") &&
                       (!strcmp(r.path, "/v1/chat/completions") || !strcmp(r.path, "/chat/completions"))) {
                handle_chat(&S, fd, r.body, r.body_len);
            } else {
                http_error(fd, 404, "not found (supported: POST /v1/chat/completions, GET /v1/models)");
            }
        }
        free(r.body);
        close(fd);
    }
    return 0;
}

// Test hook: render a chat-completions request body with the server's template.
char *ik_debug_render(const char *json) {
    jnode *req = j_parse(json, strlen(json));
    const char *err = NULL;
    size_t sys_end = 0;
    int think = (int)j_num(j_get(j_get(req, "chat_template_kwargs"), "enable_thinking"), 0);
    char *r = render_chat(j_get(req, "messages"), j_get(req, "tools"), think, &err, &sys_end);
    j_free(req);
    return r ? r : strdup(err);
}
