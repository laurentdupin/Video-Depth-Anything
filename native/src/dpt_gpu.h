#pragma once

#include "encoder_gpu.h"
#include "gpu_model.h"
#include "operators.h"
#include "vulkan.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vda_native {

class TemporalGpu;
struct TemporalFrameCache;

struct FeatureMap {
    VulkanBuffer buffer;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t channels = 0;
    std::uint32_t frames = 1;
};

class VdaGpuDpt {
public:
    VdaGpuDpt(
        VulkanContext& context,
        GpuModel& weights,
        VulkanOperators& operators,
        const ModelConfig& config);
    ~VdaGpuDpt();

    FeatureMap forward(EncoderOutput&& encoded);
    FeatureMap forward_stream(
        EncoderOutput&& encoded,
        const std::vector<const TemporalFrameCache*> history[4],
        TemporalFrameCache* output_cache[4]);

private:
    FeatureMap forward_impl(
        EncoderOutput&& encoded,
        const std::vector<const TemporalFrameCache*>* history,
        TemporalFrameCache* const* output_cache);
    const VulkanBuffer& selected_weight(const std::string& name) const;

    FeatureMap conv(
        const FeatureMap& input,
        const std::string& weight,
        const std::string& bias,
        std::uint32_t output_channels,
        std::uint32_t kernel,
        std::uint32_t stride,
        std::uint32_t padding,
        bool has_bias,
        std::uint32_t activation = 0,
        const VulkanBuffer* residual = nullptr);
    FeatureMap residual_unit(
        FeatureMap&& input,
        const std::string& prefix);
    FeatureMap fusion(
        FeatureMap&& path,
        FeatureMap&& skip,
        const std::string& prefix,
        std::uint32_t output_width,
        std::uint32_t output_height);

    VulkanContext& context_;
    GpuModel& weights_;
    VulkanOperators& operators_;
    std::uint32_t embedding_ = 0;
    std::uint32_t features_ = 0;
    std::uint32_t project_channels_[4]{};
    VulkanBuffer zero_bias_;
    std::unique_ptr<TemporalGpu> temporal_;
    bool convolution_half_weight_ = false;
};

}  // namespace vda_native
