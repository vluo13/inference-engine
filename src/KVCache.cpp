#include "hermes/KVCache.h"

#include <vector>
#include <algorithm>
#include <cassert>

#include "hermes/Tensor.h"
#include "internal/utils.h"
#include "internal/Allocator.h"
#include "internal/Storage.h"

namespace hermes {

KVCache::KVCache(size_t kv_dim, size_t block_size, DeviceType device) 
    : seq_len{}
    , kv_dim_{kv_dim}
    , block_size_{block_size}
    , key{alloc::get(device).allocate(Tensor::numel(std::vector<size_t>{block_size, kv_dim}) * sizeof(float))}
    , value{alloc::get(device).allocate(Tensor::numel(std::vector<size_t>{block_size, kv_dim}) * sizeof(float))}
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

bool KVCache::append(const Tensor& k, const Tensor& v) {
    assert(k.isContiguous());
    assert(v.isContiguous());

    if (seq_len + k.shape()[0] > block_size_) {
        return false;
    }

    std::copy(k.dataPtr(), 
              k.dataPtr() + hermes::Tensor::numel(k.shape()), 
              key.get()->data + (seq_len * kv_dim_));

    std::copy(v.dataPtr(), 
              v.dataPtr() + hermes::Tensor::numel(v.shape()), 
              value.get()->data + (seq_len * kv_dim_));
    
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