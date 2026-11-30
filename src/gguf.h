#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// ggml tensor types we know the block layout of
enum GgmlType : uint32_t {
    GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q5_0 = 6, GGML_Q5_1 = 7,
    GGML_Q8_0 = 8, GGML_Q8_1 = 9, GGML_Q2_K = 10, GGML_Q3_K = 11, GGML_Q4_K = 12,
    GGML_Q5_K = 13, GGML_Q6_K = 14, GGML_Q8_K = 15, GGML_BF16 = 30,
};
const char *ggml_type_name(uint32_t t);
// bytes for n elements (n must be a multiple of the block size); 0 if type unknown
size_t ggml_row_size(uint32_t t, int64_t n);

struct GgufValue {
    uint32_t type = 0;              // gguf value type (8 = string, 9 = array)
    uint32_t arr_type = 0;          // element type when type == 9
    int64_t i = 0;                  // integer / bool scalars
    double f = 0;                   // float scalars
    std::string s;                  // string scalar
    std::vector<std::string> strs;  // string arrays
    std::vector<double> nums;       // numeric arrays
};

struct GgufTensor {
    std::string name;
    uint32_t type;
    std::vector<int64_t> dims;  // dims[0] is the contiguous (row) dimension
    const uint8_t *data;
    size_t size;
    int64_t nelem() const { int64_t n = 1; for (auto d : dims) n *= d; return n; }
};

struct Gguf {
    uint32_t version = 0;
    std::map<std::string, GgufValue> kv;
    std::vector<GgufTensor> tensors;
    std::map<std::string, size_t> tensor_idx;

    explicit Gguf(const std::string &path);  // throws std::runtime_error
    ~Gguf();
    Gguf(const Gguf &) = delete;
    Gguf &operator=(const Gguf &) = delete;

    const GgufValue *get(const std::string &key) const;
    int64_t get_int(const std::string &key, int64_t def) const;
    double get_float(const std::string &key, double def) const;
    std::string get_str(const std::string &key, const std::string &def = "") const;
    const GgufTensor *tensor(const std::string &name) const;

private:
    void *map_ = nullptr;
    size_t map_size_ = 0;
};
