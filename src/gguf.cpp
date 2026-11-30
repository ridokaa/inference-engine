#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

namespace {
struct TypeInfo { const char *name; int block; int bytes; };

TypeInfo type_info(uint32_t t) {
    switch (t) {
    case GGML_F32: return {"F32", 1, 4};
    case GGML_F16: return {"F16", 1, 2};
    case GGML_BF16: return {"BF16", 1, 2};
    case GGML_Q4_0: return {"Q4_0", 32, 18};
    case GGML_Q4_1: return {"Q4_1", 32, 20};
    case GGML_Q5_0: return {"Q5_0", 32, 22};
    case GGML_Q5_1: return {"Q5_1", 32, 24};
    case GGML_Q8_0: return {"Q8_0", 32, 34};
    case GGML_Q8_1: return {"Q8_1", 32, 36};
    case GGML_Q2_K: return {"Q2_K", 256, 84};
    case GGML_Q3_K: return {"Q3_K", 256, 110};
    case GGML_Q4_K: return {"Q4_K", 256, 144};
    case GGML_Q5_K: return {"Q5_K", 256, 176};
    case GGML_Q6_K: return {"Q6_K", 256, 210};
    case GGML_Q8_K: return {"Q8_K", 256, 292};
    default: return {"?", 0, 0};
    }
}

// bounds-checked cursor over the mapped file (the file is untrusted input)
struct Reader {
    const uint8_t *p, *end;
    void need(size_t n) {
        if ((size_t)(end - p) < n) throw std::runtime_error("gguf: truncated file");
    }
    template <class T> T get() {
        need(sizeof(T));
        T v;
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        need(n);
        std::string s((const char *)p, n);
        p += n;
        return s;
    }
};

// reads one scalar of gguf type t into v (strings go to v.s)
void read_scalar(Reader &r, uint32_t t, GgufValue &v) {
    switch (t) {
    case 0: v.i = r.get<uint8_t>(); break;
    case 1: v.i = r.get<int8_t>(); break;
    case 2: v.i = r.get<uint16_t>(); break;
    case 3: v.i = r.get<int16_t>(); break;
    case 4: v.i = r.get<uint32_t>(); break;
    case 5: v.i = r.get<int32_t>(); break;
    case 6: v.f = r.get<float>(); v.i = (int64_t)v.f; return;
    case 7: v.i = r.get<uint8_t>() != 0; break;
    case 8: v.s = r.str(); return;
    case 10: v.i = (int64_t)r.get<uint64_t>(); break;
    case 11: v.i = r.get<int64_t>(); break;
    case 12: v.f = r.get<double>(); v.i = (int64_t)v.f; return;
    default: throw std::runtime_error("gguf: bad value type " + std::to_string(t));
    }
    v.f = (double)v.i;
}
}  // namespace

const char *ggml_type_name(uint32_t t) { return type_info(t).name; }

size_t ggml_row_size(uint32_t t, int64_t n) {
    TypeInfo ti = type_info(t);
    if (!ti.block || n % ti.block) return 0;
    return (size_t)(n / ti.block) * ti.bytes;
}

Gguf::Gguf(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    map_size_ = (size_t)st.st_size;
    map_ = mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("mmap failed: " + path); }

    const uint8_t *base = (const uint8_t *)map_;
    Reader r{base, base + map_size_};
    if (r.get<uint32_t>() != 0x46554747) throw std::runtime_error("not a GGUF file");  // "GGUF"
    version = r.get<uint32_t>();
    if (version < 2) throw std::runtime_error("GGUF v1 not supported");
    uint64_t n_tensors = r.get<uint64_t>(), n_kv = r.get<uint64_t>();

    for (uint64_t k = 0; k < n_kv; k++) {
        std::string key = r.str();
        GgufValue v;
        v.type = r.get<uint32_t>();
        if (v.type == 9) {
            v.arr_type = r.get<uint32_t>();
            uint64_t n = r.get<uint64_t>();
            if (n > map_size_) throw std::runtime_error("gguf: bad array length");
            for (uint64_t j = 0; j < n; j++) {
                GgufValue e;
                read_scalar(r, v.arr_type, e);
                if (v.arr_type == 8) v.strs.push_back(std::move(e.s));
                else v.nums.push_back(e.f);
            }
        } else {
            read_scalar(r, v.type, v);
        }
        kv[key] = std::move(v);
    }

    std::vector<uint64_t> offsets;
    for (uint64_t k = 0; k < n_tensors; k++) {
        GgufTensor t;
        t.name = r.str();
        uint32_t nd = r.get<uint32_t>();
        if (nd > 4) throw std::runtime_error("gguf: too many dims");
        for (uint32_t d = 0; d < nd; d++) t.dims.push_back((int64_t)r.get<uint64_t>());
        t.type = r.get<uint32_t>();
        offsets.push_back(r.get<uint64_t>());
        t.size = ggml_row_size(t.type, t.nelem());
        tensors.push_back(std::move(t));
    }

    uint64_t align = (uint64_t)get_int("general.alignment", 32);
    uint64_t data_start = ((uint64_t)(r.p - base) + align - 1) / align * align;
    for (size_t k = 0; k < tensors.size(); k++) {
        GgufTensor &t = tensors[k];
        uint64_t off = data_start + offsets[k];
        if (t.size == 0 && t.nelem() != 0)
            throw std::runtime_error("unsupported tensor type " + std::to_string(t.type) + " for " + t.name);
        if (off > map_size_ || t.size > map_size_ - off) throw std::runtime_error("gguf: tensor out of bounds: " + t.name);
        t.data = base + off;
        tensor_idx[t.name] = k;
    }
}

Gguf::~Gguf() {
    if (map_) munmap(map_, map_size_);
}

const GgufValue *Gguf::get(const std::string &key) const {
    auto it = kv.find(key);
    return it == kv.end() ? nullptr : &it->second;
}
int64_t Gguf::get_int(const std::string &key, int64_t def) const {
    auto v = get(key);
    return v ? v->i : def;
}
double Gguf::get_float(const std::string &key, double def) const {
    auto v = get(key);
    return v ? v->f : def;
}
std::string Gguf::get_str(const std::string &key, const std::string &def) const {
    auto v = get(key);
    return v && v->type == 8 ? v->s : def;
}
const GgufTensor *Gguf::tensor(const std::string &name) const {
    auto it = tensor_idx.find(name);
    return it == tensor_idx.end() ? nullptr : &tensors[it->second];
}
