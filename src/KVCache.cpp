#include "hermes/KVCache.h"

#include <vector>
#include <algorithm>

#include "hermes/Tensor.h"
#include "internal/utils.h"

namespace hermes {

KVCache::KVCache(size_t kv_dim, size_t block_size) 
    : seq_len{}
    , kv_dim_{kv_dim}
    , block_size_{block_size}
    , key{allocate(std::vector<size_t>{block_size, kv_dim})}
    , value{allocate(std::vector<size_t>{block_size, kv_dim})}
    {}

Tensor KVCache::read(KVCache::CacheKind kind) {
    // construct the tensor and return it
    if (kind == KVCache::CacheKind::KEY) {
        return Tensor {key, std::vector<size_t>{seq_len, kv_dim_}};
    }
    else {
        return Tensor {value, std::vector<size_t>{seq_len, kv_dim_}};
    }
}

bool KVCache::append(Tensor k, Tensor v) {
    assert(k.isContiguous());
    assert(v.isContiguous());

    if (seq_len + k.shape()[0] > block_size_) {
        return false;
    }

    std::copy(k.dataPtr(), 
              k.dataPtr() + hermes::Tensor::numel(k.shape()), 
              key.get() + (seq_len * kv_dim_));

    std::copy(v.dataPtr(), 
              v.dataPtr() + hermes::Tensor::numel(v.shape()), 
              value.get() + (seq_len * kv_dim_));
    
    seq_len += k.shape()[0];
    return true;
}

void KVCache::clear() {
    seq_len = 0;
}

size_t KVCache::cached_length() {
    return seq_len;
}

}