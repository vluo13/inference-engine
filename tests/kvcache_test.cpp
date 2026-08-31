#include <gtest/gtest.h>
#include "hermes/Tensor.h"
#include "hermes/KVCache.h"

using hermes::Tensor;
using hermes::KVCache;
using CacheKind = KVCache::CacheKind;

namespace {

constexpr size_t KV = 4;    // kv_dim
constexpr size_t BLK = 8;   // block_size
constexpr float KBASE = 1.0f;
constexpr float VBASE = 5000.0f;

// One [1, kv_dim] row; element c -> base + c so columns are identifiable and
// `base` distinguishes one append (and key vs value) from another.
Tensor makeRow(size_t kv_dim, float base) {
  Tensor t({1, kv_dim});
  float* p = t.dataPtr();
  for (size_t c = 0; c < kv_dim; ++c) p[c] = base + static_cast<float>(c);
  return t;
}

}  // namespace

TEST(KVCache, AppendThenReadSingleRow) {
  KVCache cache(KV, BLK);
  EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_EQ(cache.cached_length(), 1u);

  Tensor k = cache.read(CacheKind::KEY);
  Tensor v = cache.read(CacheKind::VALUE);
  ASSERT_EQ(k.shape(), (std::vector<size_t>{1, KV}));
  ASSERT_EQ(v.shape(), (std::vector<size_t>{1, KV}));
  for (size_t c = 0; c < KV; ++c) {
    EXPECT_FLOAT_EQ(k.dataPtr()[c], KBASE + c);
    EXPECT_FLOAT_EQ(v.dataPtr()[c], VBASE + c);
  }
}

// Each append carries a distinct base encoding its position, so a wrong
// destination offset (missing *kv_dim, or clobbering a prior row) is caught
// by value rather than just by length.
TEST(KVCache, IncrementalAppendsLandAtCorrectOffset) {
  KVCache cache(KV, BLK);
  const size_t n = 5;
  for (size_t pos = 0; pos < n; ++pos) {
    float kb = KBASE + static_cast<float>(pos) * 1000.0f;
    float vb = VBASE + static_cast<float>(pos) * 1000.0f;
    EXPECT_TRUE(cache.append(makeRow(KV, kb), makeRow(KV, vb)));
    EXPECT_EQ(cache.cached_length(), pos + 1);
  }

  Tensor k = cache.read(CacheKind::KEY);
  Tensor v = cache.read(CacheKind::VALUE);
  ASSERT_EQ(k.shape(), (std::vector<size_t>{n, KV}));
  ASSERT_EQ(v.shape(), (std::vector<size_t>{n, KV}));
  for (size_t pos = 0; pos < n; ++pos) {
    for (size_t c = 0; c < KV; ++c) {
      EXPECT_FLOAT_EQ(k.dataPtr()[pos * KV + c],
                      KBASE + static_cast<float>(pos) * 1000.0f + c);
      EXPECT_FLOAT_EQ(v.dataPtr()[pos * KV + c],
                      VBASE + static_cast<float>(pos) * 1000.0f + c);
    }
  }
}

// read must reflect only what has been appended so far, growing by one each time.
TEST(KVCache, ReadReflectsCurrentLength) {
  KVCache cache(KV, BLK);
  EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_EQ(cache.read(CacheKind::KEY).shape()[0], 1u);
  EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_EQ(cache.read(CacheKind::KEY).shape()[0], 2u);
  EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_EQ(cache.read(CacheKind::KEY).shape()[0], 3u);
}

TEST(KVCache, ClearResetsLengthAndReusesBuffer) {
  KVCache cache(KV, BLK);
  EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  ASSERT_EQ(cache.cached_length(), 2u);

  cache.clear();
  EXPECT_EQ(cache.cached_length(), 0u);

  // writes resume at position 0 after clear
  EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_EQ(cache.cached_length(), 1u);
  Tensor k = cache.read(CacheKind::KEY);
  ASSERT_EQ(k.shape()[0], 1u);
  for (size_t c = 0; c < KV; ++c) EXPECT_FLOAT_EQ(k.dataPtr()[c], KBASE + c);
}

TEST(KVCache, AppendPastCapacityReturnsFalse) {
  KVCache cache(KV, BLK);
  for (size_t i = 0; i < BLK; ++i)
    EXPECT_TRUE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_EQ(cache.cached_length(), BLK);

  EXPECT_FALSE(cache.append(makeRow(KV, KBASE), makeRow(KV, VBASE)));
  EXPECT_EQ(cache.cached_length(), BLK);  // failed append must not advance
}