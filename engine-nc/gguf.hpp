#pragma once
// Reads the tensors of a GGUF file (and its split parts) in place, through a read-only mapping.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nc {

enum GgmlType : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, IQ3_S = 21, BF16 = 30 };

inline size_t type_bytes(uint32_t type, uint64_t n) {
    switch (type) {
        case F32: return 4 * n;
        case F16: case BF16: return 2 * n;
        case Q8_0: return n / 32 * 34;
        case IQ3_S: return n / 256 * 110;
    }
    throw std::runtime_error("unsupported tensor type " + std::to_string(type));
}

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;   // dims[0] is the row length (input width)
    uint32_t type = 0;
    const uint8_t* data = nullptr;
    size_t bytes = 0;
    uint64_t count() const { uint64_t n = 1; for (auto d : dims) n *= d; return n; }
    uint64_t rows() const { return count() / dims[0]; }
};

class Gguf {
    struct Map {
        const uint8_t* base = nullptr; size_t bytes = 0;
        explicit Map(const std::string& path) {
            const int fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("cannot open " + path);
            struct stat st{};
            if (fstat(fd, &st)) { close(fd); throw std::runtime_error("cannot stat " + path); }
            bytes = st.st_size;
            void* p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
            base = static_cast<const uint8_t*>(p);
        }
        ~Map() { munmap(const_cast<uint8_t*>(base), bytes); }
    };
    std::vector<std::unique_ptr<Map>> maps_;

    struct Reader {
        const uint8_t* p; const uint8_t* end;
        template <class T> T get() {
            if (p + sizeof(T) > end) throw std::runtime_error("truncated GGUF header");
            T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
        }
        std::string str() {
            const uint64_t n = get<uint64_t>();
            if (p + n > end) throw std::runtime_error("truncated GGUF string");
            std::string s(reinterpret_cast<const char*>(p), n); p += n; return s;
        }
    };
    void value(Reader& r, uint32_t type, const std::string& key) {
        switch (type) {
            case 0: numbers[key] = r.get<uint8_t>(); return;
            case 1: numbers[key] = r.get<int8_t>(); return;
            case 7: r.p += 1; return;
            case 2: numbers[key] = r.get<uint16_t>(); return;
            case 3: numbers[key] = r.get<int16_t>(); return;
            case 4: numbers[key] = r.get<uint32_t>(); return;
            case 5: numbers[key] = r.get<int32_t>(); return;
            case 6: numbers[key] = r.get<float>(); return;
            case 10: numbers[key] = double(r.get<uint64_t>()); return;
            case 11: numbers[key] = double(r.get<int64_t>()); return;
            case 12: numbers[key] = r.get<double>(); return;
            case 8: strings[key] = r.str(); return;
            case 9: {
                const uint32_t t = r.get<uint32_t>(); const uint64_t n = r.get<uint64_t>();
                for (uint64_t i = 0; i < n; ++i) value(r, t, "");
                return;
            }
        }
        throw std::runtime_error("unknown GGUF value type in " + key);
    }
    void read(const std::string& path) {
        maps_.push_back(std::make_unique<Map>(path));
        const Map& m = *maps_.back();
        Reader r{m.base, m.base + m.bytes};
        if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error(path + " is not a GGUF file");
        if (r.get<uint32_t>() != 3) throw std::runtime_error(path + ": only GGUF v3 is read");
        const uint64_t n_tensors = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = r.str();
            value(r, r.get<uint32_t>(), key);
            if (key == "general.alignment") align = uint64_t(numbers[key]);
        }
        std::vector<Tensor> found;
        std::vector<uint64_t> offsets;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor t; t.name = r.str();
            const uint32_t nd = r.get<uint32_t>();
            for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(r.get<uint64_t>());
            while (t.dims.size() > 1 && t.dims.back() == 1) t.dims.pop_back();
            t.type = r.get<uint32_t>();
            offsets.push_back(r.get<uint64_t>());
            found.push_back(std::move(t));
        }
        const uint64_t data = (uint64_t(r.p - m.base) + align - 1) / align * align;
        for (size_t i = 0; i < found.size(); ++i) {
            Tensor& t = found[i];
            t.bytes = type_bytes(t.type, t.count());
            if (data + offsets[i] + t.bytes > m.bytes) throw std::runtime_error("tensor outside file: " + t.name);
            t.data = m.base + data + offsets[i];
            tensors[t.name] = std::move(t);
        }
    }

public:
    std::map<std::string, Tensor> tensors;
    std::map<std::string, double> numbers;
    std::map<std::string, std::string> strings;

    explicit Gguf(const std::string& first) {
        read(first);
        const auto split = numbers.find("split.count");
        if (split == numbers.end() || split->second <= 1) return;
        // NAME-00001-of-0000N.gguf: the other parts sit beside the first.
        const std::string tag = "-00001-of-";
        const size_t at = first.rfind(tag);
        if (at == std::string::npos) throw std::runtime_error("split GGUF without -00001-of- in its name");
        const int parts = int(split->second);
        for (int i = 2; i <= parts; ++i) {
            char part[16]; std::snprintf(part, sizeof part, "-%05d-of-", i);
            read(first.substr(0, at) + part + first.substr(at + tag.size()));
        }
    }
    const Tensor& at(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    const Tensor* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    // Fast content fingerprint of the loaded GGUF parts (for saved-session compatibility).
    uint64_t fingerprint() const {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
        };
        for (const auto& m : maps_) {
            mix(&m->bytes, sizeof(m->bytes));
            const size_t chunk = std::min<size_t>(4096, m->bytes);
            for (int i = 0; i < 64 && chunk > 0; ++i) {
                const size_t off = m->bytes > chunk ? (m->bytes - chunk) / 63 * i : 0;
                mix(m->base + off, chunk);
            }
        }
        return h;
    }
};

}  // namespace nc
