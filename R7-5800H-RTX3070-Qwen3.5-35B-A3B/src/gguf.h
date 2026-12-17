// Minimal read-only GGUF (v3) parser: metadata + tensor directory over an mmap.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>

enum GgmlType : uint32_t {
    GT_F32 = 0, GT_F16 = 1, GT_Q8_0 = 8, GT_Q5_K = 13, GT_Q6_K = 14,
    GT_IQ3_XXS = 18, GT_IQ4_XS = 23, GT_BF16 = 30,
};

// bytes per block / weights per block of the formats this engine handles
size_t ggml_type_block_bytes(uint32_t t);
int ggml_type_block_size(uint32_t t);
const char *ggml_type_name(uint32_t t);
size_t ggml_row_bytes(uint32_t t, int64_t n);

struct GgufValue {
    uint32_t type = 0;
    int64_t i = 0;
    double f = 0;
    std::string s;
    uint32_t arr_type = 0;
    std::vector<int64_t> ai;      // integer arrays
    std::vector<double> af;       // float arrays
    std::vector<std::string> as;  // string arrays
};

struct GgufTensor {
    std::string name;
    uint32_t type;
    int nd;
    int64_t ne[4];   // ne[0] = contiguous dimension
    uint64_t offset; // absolute file offset
    uint64_t nbytes;
    const uint8_t *data;
};

struct Gguf {
    int fd = -1;
    uint8_t *map = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, GgufValue> kv;
    std::vector<GgufTensor> tensors;
    std::unordered_map<std::string, int> tindex;

    bool open(const char *path);
    void close();
    const GgufTensor *find(const std::string &name) const;
    const GgufTensor &get(const std::string &name) const; // dies if missing
    int64_t get_int(const std::string &k, int64_t def = -1) const;
    double get_float(const std::string &k, double def = 0) const;
    // release page cache for a byte range of the file (after it was consumed)
    void drop_range(uint64_t off, uint64_t len) const;
};
