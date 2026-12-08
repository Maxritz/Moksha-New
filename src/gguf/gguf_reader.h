// MOKSHA — zero-copy GGUF v2/v3 reader.
//
// The file is mapped once; all metadata strings and tensor payloads point into
// that mapping. Only the KV/tensor tables are materialised, in caller arena.
#ifndef MOKSHA_GGUF_GGUF_READER_H
#define MOKSHA_GGUF_GGUF_READER_H

#include <string_view>

#include "core/arena.h"
#include "core/types.h"

namespace moksha {

struct GgufString {
    const char* data = nullptr;
    u64 len = 0;
    std::string_view view() const { return std::string_view(data ? data : "", len); }
};

// GGUF metadata value types.
enum : u32 {
    GGUF_UINT8 = 0,
    GGUF_INT8 = 1,
    GGUF_UINT16 = 2,
    GGUF_INT16 = 3,
    GGUF_UINT32 = 4,
    GGUF_INT32 = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL = 7,
    GGUF_STRING = 8,
    GGUF_ARRAY = 9,
    GGUF_UINT64 = 10,
    GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12,
};

struct GgufValue {
    u32 type = GGUF_UINT32;
    u64 u = 0;
    i64 i = 0;
    f64 f = 0;
    bool b = false;
    GgufString s{};
    // Arrays only:
    u32 arr_type = 0;
    u64 arr_count = 0;
    const void* arr_data = nullptr;   // numeric arrays: raw little-endian values
    const GgufString* arr_strs = nullptr;
};

struct GgufKv {
    GgufString key{};
    GgufValue value{};
};

struct GgufTensor {
    GgufString name{};
    u32 n_dims = 0;
    u64 ne[4] = {1, 1, 1, 1};
    TensorType type = TensorType::Unknown;
    u64 offset = 0;      // relative to the tensor data section
    const u8* data = nullptr;
    u64 n_elements = 0;
    u64 nbytes = 0;
    u64 row_bytes = 0;   // bytes of one ne[0] row (0 when the row is not block aligned)
    u64 expert_stride = 0;  // ne[1] rows (valid when n_dims == 3)
    bool supported = false;   // quantisation this build can execute
};

class GgufFile {
  public:
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile() { close(); }

    bool open(const char* path, Arena& arena, char* err, u64 err_len);
    void close();

    u32 version() const { return version_; }
    u64 n_kv() const { return n_kv_; }
    u64 n_tensors() const { return n_tensors_; }
    const GgufKv* kv(const char* key) const;
    // Metadata by table position, for tools that describe a file they do not
    // know the keys of (a new architecture's hyperparameters).
    const GgufKv* kv_index(u64 i) const { return i < n_kv_ ? &kvs_[i] : nullptr; }
    const GgufTensor* tensor(const char* name) const;
    const GgufTensor* tensor_index(u32 i) const { return i < n_tensors_ ? &tensors_[i] : nullptr; }
    // gptoss_moe uses HF-style names; map blk.N.<suffix> to the HF equivalent.
    const GgufTensor* hf_alias(const char* name) const;

    // Typed metadata helpers (return false when missing or wrong type).
    bool get_u32(const char* key, u32* out) const;
    bool get_u64(const char* key, u64* out) const;
    bool get_f32(const char* key, f32* out) const;
    bool get_bool(const char* key, bool* out) const;
    bool get_str(const char* key, GgufString* out) const;
    // tokenizer.ggml.tokens (array of strings)
    bool token_array(const GgufString** arr, u64* count) const;

    const u8* file_data() const { return data_; }
    u64 file_data_size() const { return data_size_; }
    // Absolute file offset of the tensor data section (needed for pread).
    u64 data_file_offset() const {
        return data_ ? static_cast<u64>(data_ - static_cast<const u8*>(map_)) : 0;
    }
    // Tensors whose quantisation this build cannot execute. `open()` still
    // parses the container so `--inspect` can describe any GGUF; loading one is
    // rejected explicitly by the engine instead of silently miscomputing.
    u64 n_unsupported() const { return n_unsupported_; }
    const GgufTensor* first_unsupported() const { return first_unsupported_; }

    u64 alignment() const { return alignment_; }
    int fd() const { return fd_; }
    const u64* tensor_offsets() const { return tensor_offsets_; }
    u64 mapping_size() const { return map_size_; }
    const char* path() const { return path_; }

  private:
    int fd_ = -1;
    void* map_ = nullptr;
    u64 map_size_ = 0;
    u32 version_ = 0;
    u64 n_kv_ = 0;
    u64 n_tensors_ = 0;
    GgufKv* kvs_ = nullptr;
    GgufTensor* tensors_ = nullptr;
    u64* tensor_offsets_ = nullptr;
    const u8* data_ = nullptr;
    u64 data_size_ = 0;
    u64 alignment_ = 32;
    u64 n_unsupported_ = 0;
    const GgufTensor* first_unsupported_ = nullptr;
    char path_[512] = {0};
    Arena* arena_ = nullptr;
};

const char* gguf_type_name(u32 t);

}  // namespace moksha

#endif  // MOKSHA_GGUF_GGUF_READER_H
