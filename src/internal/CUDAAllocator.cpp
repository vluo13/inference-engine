#include <memory>
#include <set>
#include <cassert>
#include <cuda_runtime.h>

#include "internal/Allocator.h"
#include "internal/Storage.h"
#include "hermes/DeviceType.h"

namespace hermes {

namespace {

constexpr size_t MB = 1024 * 1024;

struct Block {
        float* data;
        size_t size;
        Block* next;
        Block* prev;
        bool free;
        bool small; // which pool this belongs to, can't go off size since we always allocate at least 2 MB, even for small requests
    };

struct BlockCmp {
    using is_transparent = void;

    bool operator()(const Block* a, const Block* b) const {
        if (a->size != b->size) {
            return a->size < b->size;
        }
        return a->data < b->data;
    }

    bool operator()(const Block* a, std::size_t size) const {
        return a->size < size;
    }
};

/**
 * Does not attempt to free cached blocks if memory runs out
 */
class CUDAAllocator : public Allocator {
public:
    std::shared_ptr<Storage> allocate(size_t bytes) override;
    void deallocate(void* ctx) override;
private:
    std::set<Block*, BlockCmp> small_pool;
    std::set<Block*, BlockCmp> big_pool;

    size_t round_size(size_t bytes);
    Block* allocate_new_block(size_t bytes);
    void maybe_split_block(Block* block, size_t size);
    void insert_block(Block* block);
    void remove_block(Block* block);
};

std::shared_ptr<Storage> CUDAAllocator::allocate(size_t bytes) {
    Block* block = nullptr;
    size_t rounded = round_size(bytes);
    auto& pool = (bytes <= MB) ? small_pool : big_pool;

    auto it = pool.lower_bound(rounded);
    if (it != pool.end()) {
        block = *it;
        remove_block(block);
    }

    if (block == nullptr) {
        block = allocate_new_block(rounded);
    }

    maybe_split_block(block, rounded);
    block->free = false;
    return std::make_shared<Storage>(block->data, block, this, DeviceType::CUDA);
}

void CUDAAllocator::deallocate(void* ctx) {
    Block* block = static_cast<Block*>(ctx);
    block->free = true;

    // merge if can
    if (block->next != nullptr) {
        Block* next_block = block->next;
        if (next_block->free) {
            block->size += next_block->size;
            block->next = next_block->next;
            if (block->next != nullptr) {
                block->next->prev = block;
            }
            remove_block(next_block);
            delete next_block;
        }
    }
    if (block->prev != nullptr) {
        Block* prev_block = block->prev;
        if (prev_block->free) {
            remove_block(prev_block); // the pool is sorted by size, so take it out before changing the size
            prev_block->size += block->size;
            prev_block->next = block->next;
            if (prev_block->next != nullptr) {
                prev_block->next->prev = prev_block;
            }
            delete block;
            insert_block(prev_block);
            return;
        }
    }

    insert_block(block);
}

// multiple of 512
size_t CUDAAllocator::round_size(size_t bytes) {
    return ((bytes + 511) / 512) * 512;
}

Block* CUDAAllocator::allocate_new_block(size_t bytes) {
    void* ptr = nullptr;
    size_t allocated = bytes;
    bool small = bytes <= MB;
    if (small) {
        allocated = 2 * MB;
    }
    else if (allocated < 10 * MB) {
        allocated = 20 * MB;
    }
    else {
        // multiple of 2 MB
        allocated = ((allocated + ((2 * MB) - 1)) / (2 * MB)) * (2 * MB);
    }

    if (cudaMalloc(&ptr, allocated > 0 ? allocated : 1) != cudaSuccess) throw std::bad_alloc();

    Block* block = new Block(static_cast<float*>(ptr), allocated, nullptr, nullptr, true, small);
    return block;
}

void CUDAAllocator::maybe_split_block(Block* block, size_t size) {
    assert(block != nullptr);
    size_t remaining = block->size - size;
    bool should_split = (size < MB && remaining > 512) || (size >= MB && remaining > MB);
    if (!should_split) {
        return;
    }
    Block* rest = new Block(reinterpret_cast<float*>(reinterpret_cast<char*>(block->data) + size), remaining, block->next, block, true, block->small);
    if (rest->next != nullptr) {
        rest->next->prev = rest;
    }
    block->size = size;
    block->next = rest;

    insert_block(rest);
}

void CUDAAllocator::insert_block(Block* block) {
    if (block->small) {
        small_pool.insert(block);
    }
    else {
        big_pool.insert(block);
    }
}

void CUDAAllocator::remove_block(Block* block) {
    if (block->small) {
        small_pool.erase(block);
    }
    else {
        big_pool.erase(block);
    }
}

} // namespace anon

namespace alloc {

Allocator& cuda() {
    static Allocator* allocator = new CUDAAllocator();
    return *allocator;
}

} // namespace alloc
} // namespace hermes