#include "hermes/KVCache.h"

#include <vector>
#include <algorithm>
#include <cassert>

#include "hermes/Tensor.h"
#include "internal/utils.h"
#include "internal/Allocator.h"
#include "internal/Backend.h"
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

    backend::get(key->device).copyData(k.dataPtr(), key->data + (seq_len * kv_dim_), Tensor::numel(k.shape()));
    backend::get(key->device).copyData(v.dataPtr(), value->data + (seq_len * kv_dim_), Tensor::numel(v.shape()));
    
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