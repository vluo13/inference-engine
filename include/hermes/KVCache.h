#ifndef HERMES_CACHE_H
#define HERMES_CACHE_H

#include <memory>

#include "hermes/Tensor.h"
#include "hermes/DeviceType.h"

namespace hermes {

struct Storage;

class KVCache {
public:
    enum class CacheKind {
        KEY,
        VALUE
    };
    
    explicit KVCache(size_t kv_dim, size_t block_size, DeviceType devive = DeviceType::CPU);
    Tensor read(CacheKind kind);
    bool append(const Tensor& k, const Tensor& v);
    void clear();
    size_t cached_length();
private:
    size_t seq_len;
    size_t kv_dim_;
    size_t block_size_;
    std::shared_ptr<Storage> key;
    std::shared_ptr<Storage> value;
};

}

#endif

// this should just store a data buffer for the keys and then one for the values
// and then during decode we just update the buffer with the new thing
// then just get a tensor view over both buffers and go to work
// and then we can have then kv cache return a const ref
// we should probably store a vector of KVCaches such that the indexes match up
// with the transformers
// so when we call forward on the transformer, we know the corresponding cache
// but then how do we pass the transformers down to the forward
// maybe we just pass the cache down by ref and construct the view inside
// that makes more sense since we want to write to the ref first
// even though we dont usually want to work with non const ref,
// feel like it makes sense in this case since we want to utilize the allocated
// kvcache memory, dont want to have to make expensive copies