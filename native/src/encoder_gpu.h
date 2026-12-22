#pragma once

#include "gpu_model.h"
#include "model_config.h"
#include "operators.h"
#include "vulkan.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vda_native {

struct EncoderOutput {
    std::vector<VulkanBuffer> features;
    std::uint32_t frames = 0;
    std::uint32_t patch_width = 0;
    std::uint32_t patch_height = 0;
    std::uint32_t tokens = 0;
    std::uint32_t embedding = 0;
};

class VdaGpuEncoder {
public:
    VdaGpuEncoder(
        VulkanContext& context,
        GpuModel& weights,
        VulkanOperators& operators,
        const ModelConfig& config);

    EncoderOutput forward(
        const VulkanBuffer& image,
        std::uint32_t frames,
        std::uint32_t width,
        std::uint32_t height);

private:
    EncoderOutput forward_batch(
        const VulkanBuffer& image,
        std::uint32_t frames,
        std::uint32_t width,
        std::uint32_t height);
    const VulkanBuffer& linear_weight(const std::string& name) const;
    void linear(
        VulkanBuffer& output, const VulkanBuffer& input,
        const std::string& weight_name, const std::string& bias_name,
        std::uint32_t rows, std::uint32_t input_columns,
        std::uint32_t output_columns, bool gelu = false);

    VulkanContext& context_;
    GpuModel& weights_;
    VulkanOperators& operators_;
    std::uint32_t embedding_ = 0;
    std::uint32_t heads_ = 0;
    std::uint32_t blocks_ = 0;
    std::uint32_t capture_[4]{};
    bool linear_block16_ = false;
    bool linear_half_weight_ = false;
};

}  // namespace vda_native
