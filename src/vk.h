#pragma once
#include <memory>

#include "model.h"

// Vulkan compute backend. Takes a parsed CPU Model (config + validated weight views), uploads the weights once,
// keeps activations and the KV cache on the GPU, and runs one command buffer per token.
struct VkModel {
    explicit VkModel(const Model &m);
    ~VkModel();
    const float *forward(int token, int pos);  // returns logits[n_vocab] (host memory)

    struct Impl;
    std::unique_ptr<Impl> impl;
};
