#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

size_t ggml_type_block_bytes(uint32_t t) {
    switch (t) {
    case GT_F32: return 4;
    case GT_F16: case GT_BF16: return 2;
    case GT_Q8_0: return 34;
    case GT_Q5_K: return 176;
    case GT_Q6_K: return 210;
    case GT_IQ3_XXS: return 98;
    case GT_IQ4_XS: return 136;
    }
    fprintf(stderr, "fatal: unsupported ggml type %u\n", t);
    exit(1);
}
int ggml_type_block_size(uint32_t t) {
    switch (t) {
    case GT_F32: case GT_F16: case GT_BF16: return 1;
    case GT_Q8_0: return 32;
    default: return 256;
    }
}
const char *ggml_type_name(uint32_t t) {
    switch (t) {
    case GT_F32: return "F32";
    case GT_F16: return "F16";
    case GT_BF16: return "BF16";
    case GT_Q8_0: return "Q8_0";
    case GT_Q5_K: return "Q5_K";
    case GT_Q6_K: return "Q6_K";
    case GT_IQ3_XXS: return "IQ3_XXS";
    case GT_IQ4_XS: return "IQ4_XS";
    }
    return "?";
}
size_t ggml_row_bytes(uint32_t t, int64_t n) { return (size_t)(n / ggml_type_block_size(t)) * ggml_type_block_bytes(t); }

namespace {
struct Rd {
    const uint8_t *p, *end;
    template <class T> T get() {
        if (p + sizeof(T) > end) { fprintf(stderr, "fatal: gguf truncated\n"); exit(1); }
        T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        if (p + n > end) { fprintf(stderr, "fatal: gguf truncated\n"); exit(1); }
        std::string s((const char *)p, n); p += n; return s;
    }
};
enum { V_U8, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR, V_U64, V_I64, V_F64 };
bool is_int(uint32_t t) { return t <= V_I32 || t == V_BOOL || t == V_U64 || t == V_I64; }
int64_t read_int(Rd &r, uint32_t t) {
    switch (t) {
    case V_U8: return r.get<uint8_t>();
    case V_I8: return r.get<int8_t>();
    case V_U16: return r.get<uint16_t>();
    case V_I16: return r.get<int16_t>();
    case V_U32: return r.get<uint32_t>();
    case V_I32: return r.get<int32_t>();
    case V_BOOL: return r.get<uint8_t>();
    case V_U64: return (int64_t)r.get<uint64_t>();
    case V_I64: return r.get<int64_t>();
    }
    return 0;
}
} // namespace

bool Gguf::open(const char *path) {
    fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    fstat(fd, &st);
    size = st.st_size;
    map = (uint8_t *)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { map = nullptr; return false; }
    Rd r{map, map + size};
    if (r.get<uint32_t>() != 0x46554747u) { fprintf(stderr, "not a GGUF file\n"); return false; }
    uint32_t ver = r.get<uint32_t>();
    if (ver < 2) { fprintf(stderr, "GGUF v%u unsupported\n", ver); return false; }
    uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
    for (uint64_t i = 0; i < nkv; i++) {
        std::string key = r.str();
        GgufValue v;
        v.type = r.get<uint32_t>();
        if (is_int(v.type)) { v.i = read_int(r, v.type); v.f = (double)v.i; }
        else if (v.type == V_F32) { v.f = r.get<float>(); v.i = (int64_t)v.f; }
        else if (v.type == V_F64) { v.f = r.get<double>(); v.i = (int64_t)v.f; }
        else if (v.type == V_STR) v.s = r.str();
        else if (v.type == V_ARR) {
            v.arr_type = r.get<uint32_t>();
            uint64_t n = r.get<uint64_t>();
            for (uint64_t k = 0; k < n; k++) {
                if (is_int(v.arr_type)) v.ai.push_back(read_int(r, v.arr_type));
                else if (v.arr_type == V_F32) v.af.push_back(r.get<float>());
                else if (v.arr_type == V_F64) v.af.push_back(r.get<double>());
                else if (v.arr_type == V_STR) v.as.push_back(r.str());
                else { fprintf(stderr, "fatal: gguf nested arrays unsupported\n"); exit(1); }
            }
        } else { fprintf(stderr, "fatal: gguf value type %u\n", v.type); exit(1); }
        kv[key] = std::move(v);
    }
    for (uint64_t i = 0; i < nt; i++) {
        GgufTensor t;
        t.name = r.str();
        t.nd = r.get<uint32_t>();
        for (int k = 0; k < 4; k++) t.ne[k] = 1;
        for (int k = 0; k < t.nd; k++) t.ne[k] = (int64_t)r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        tensors.push_back(t);
    }
    size_t align = (size_t)get_int("general.alignment", 32);
    size_t data_off = ((size_t)(r.p - map) + align - 1) / align * align;
    for (size_t i = 0; i < tensors.size(); i++) {
        auto &t = tensors[i];
        t.offset += data_off;
        int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        t.nbytes = (uint64_t)(n / ggml_type_block_size(t.type)) * ggml_type_block_bytes(t.type);
        if (t.offset + t.nbytes > size) { fprintf(stderr, "fatal: tensor %s out of file\n", t.name.c_str()); exit(1); }
        t.data = map + t.offset;
        tindex[t.name] = (int)i;
    }
    return true;
}

void Gguf::close() {
    if (map) munmap(map, size);
    if (fd >= 0) ::close(fd);
    map = nullptr;
    fd = -1;
}

const GgufTensor *Gguf::find(const std::string &name) const {
    auto it = tindex.find(name);
    return it == tindex.end() ? nullptr : &tensors[it->second];
}
const GgufTensor &Gguf::get(const std::string &name) const {
    const GgufTensor *t = find(name);
    if (!t) { fprintf(stderr, "fatal: tensor %s missing\n", name.c_str()); exit(1); }
    return *t;
}
int64_t Gguf::get_int(const std::string &k, int64_t def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second.i;
}
double Gguf::get_float(const std::string &k, double def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second.f;
}
void Gguf::drop_range(uint64_t off, uint64_t len) const {
    uint64_t a = off & ~4095ull;
    madvise(map + a, (off + len - a + 4095) & ~4095ull, MADV_DONTNEED);
    posix_fadvise(fd, (off_t)a, (off_t)(off + len - a), POSIX_FADV_DONTNEED);
}
