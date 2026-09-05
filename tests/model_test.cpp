#include <string>
#include <vector>
#include <stdexcept>

#include <gtest/gtest.h>
#include "test_utils.h"
#include "hermes/Tensor.h"
#include "hermes/model.h"
#include "hermes/ops.h"

namespace {

// Load weights once — 500MB per test would be absurd.
hermes::GPT2& model() {
    static hermes::GPT2 m = hermes::GPT2::load(
        "/Users/vincentluo/projects/inference-engine/weights/weights.bin");
    return m;
}

hermes::GPT2& metalModel() {
    static hermes::GPT2 m = hermes::GPT2::load(
        "/Users/vincentluo/projects/inference-engine/weights/weights.bin", hermes::DeviceType::METAL);
    return m;
}

// The kv cache lives inside the shared model, so start every cached test from
// an empty one. generate() with no room to generate just clears the cache.
void resetCache(hermes::GPT2& m) {
    m.generate(std::vector<int>{0}, 0);
}

hermes::Tensor toTensor(const std::vector<int>& tokens) {
    hermes::Tensor t{std::vector<size_t>{tokens.size()}};
    for (size_t i = 0; i < tokens.size(); ++i)
        t.dataPtr()[i] = static_cast<float>(tokens[i]);
    return t;
}

// Deterministic in-range token ids. Content doesn't affect control flow (no
// data-dependent branching), so only T matters for coverage.
hermes::Tensor makeSeq(size_t T) {
    std::vector<int> t(T);
    for (size_t i = 0; i < T; ++i)
        t[i] = static_cast<int>((i * 7919) % 50257);
    return toTensor(t);
}

}

TEST(GPT2Forward, Prompt8) {
    std::vector<int> tokens = {15496, 11, 314, 1101, 257, 3303, 2746, 11};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_prompt8.bin");
    expectTensorEq(expected, model().forward(toTensor(tokens)), 1e-3f);
}

TEST(GPT2Forward, SingleToken) {
    // T=1: degenerate causal mask (attends only to itself), first wpe row only.
    std::vector<int> tokens = {15496};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_single.bin");
    expectTensorEq(expected, model().forward(toTensor(tokens)), 1e-3f);
}

TEST(GPT2Forward, Long300) {
    // Large T×T mask, deep into wpe. Bugs invisible at T=8 surface here.
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_long300.bin");
    expectTensorEq(expected, model().forward(makeSeq(300)), 1e-3f);
}

TEST(GPT2Forward, MaxBlockSize) {
    // T=1024 exactly: wpe has 1024 rows, so this is the off-by-one boundary.
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_max1024.bin");
    expectTensorEq(expected, model().forward(makeSeq(1024)), 1e-3f);
}

TEST(GPT2Forward, ThrowsBeyondBlockSize) {
    // wpe only has block_size rows; longer sequences must be rejected, not
    // silently read out of bounds.
    EXPECT_THROW(model().forward(makeSeq(1025)), std::runtime_error);
}

TEST(GPT2ForwardCached, Prompt8) {
    resetCache(model());
    std::vector<int> tokens = {15496, 11, 314, 1101, 257, 3303, 2746, 11};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_prompt8.bin");
    hermes::Tensor out = model().forward_cached(toTensor(tokens));
    expectTensorEq(expected, out, 1e-3f);
}

TEST(GPT2ForwardCached, SingleToken) {
    resetCache(model());
    std::vector<int> tokens = {15496};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_single.bin");
    hermes::Tensor out = model().forward_cached(toTensor(tokens));
    expectTensorEq(expected, out, 1e-3f);
}

TEST(GPT2ForwardCached, Long300) {
    resetCache(model());
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_long300.bin");
    hermes::Tensor out = model().forward_cached(makeSeq(300));
    expectTensorEq(expected, out, 1e-3f);
}

TEST(GPT2ForwardCached, MaxBlockSize) {
    resetCache(model());
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_max1024.bin");
    hermes::Tensor out = model().forward_cached(makeSeq(1024));
    expectTensorEq(expected, out, 1e-3f);
}

TEST(GPT2ForwardCached, ThrowsBeyondBlockSize) {
    resetCache(model());
    EXPECT_THROW(model().forward_cached(makeSeq(1025)), std::runtime_error);
}

#ifdef __APPLE__

TEST(GPT2ForwardMetal, Prompt8) {
    
    std::vector<int> tokens = {15496, 11, 314, 1101, 257, 3303, 2746, 11};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_prompt8.bin");
    hermes::Tensor out = metalModel().forward(hermes::copy(toTensor(tokens), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetal, SingleToken) {
    
    std::vector<int> tokens = {15496};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_single.bin");
    hermes::Tensor out = metalModel().forward(hermes::copy(toTensor(tokens), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetal, Long300) {
    
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_long300.bin");
    hermes::Tensor out = metalModel().forward(hermes::copy(makeSeq(300), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetal, MaxBlockSize) {
    
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_max1024.bin");
    hermes::Tensor out = metalModel().forward(hermes::copy(makeSeq(1024), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetal, ThrowsBeyondBlockSize) {
    
    EXPECT_THROW(metalModel().forward(hermes::copy(makeSeq(1025), hermes::DeviceType::METAL)), std::runtime_error);
}

TEST(GPT2ForwardMetalCached, Prompt8) {
    resetCache(metalModel());
    std::vector<int> tokens = {15496, 11, 314, 1101, 257, 3303, 2746, 11};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_prompt8.bin");
    hermes::Tensor out = metalModel().forward_cached(hermes::copy(toTensor(tokens), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetalCached, SingleToken) {
    resetCache(metalModel());
    std::vector<int> tokens = {15496};
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_single.bin");
    hermes::Tensor out = metalModel().forward_cached(hermes::copy(toTensor(tokens), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetalCached, Long300) {
    resetCache(metalModel());
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_long300.bin");
    hermes::Tensor out = metalModel().forward_cached(hermes::copy(makeSeq(300), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetalCached, MaxBlockSize) {
    resetCache(metalModel());
    hermes::Tensor expected = loadTensor(
        TENSOR_DIR"logits_max1024.bin");
    hermes::Tensor out = metalModel().forward_cached(hermes::copy(makeSeq(1024), hermes::DeviceType::METAL));
    expectTensorEq(expected, hermes::copy(out, hermes::DeviceType::CPU), 1e-3f);
}

TEST(GPT2ForwardMetalCached, ThrowsBeyondBlockSize) {
    resetCache(metalModel());
    EXPECT_THROW(metalModel().forward_cached(hermes::copy(makeSeq(1025), hermes::DeviceType::METAL)), std::runtime_error);
}

#endif // __APPLE__
