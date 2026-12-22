#pragma once

#include "dpt_gpu.h"
#include "gpu_model.h"
#include "operators.h"
#include "vulkan.h"

#include <cstdint>
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace vda_native {

// Key and value rows of all live stream frames of one temporal module, one
// buffer per attention layer. The shader reads the frames in place. Work on the
// queue runs in order, so a slot can be reused while earlier frames that read
// it are still running.
struct TemporalHistory {
    // A stream keeps 43 frames and produces one more.
    static constexpr std::uint32_t slots = 44;
    std::array<VulkanBuffer, 2> rows;
    VkDeviceSize frame_bytes = 0;
    std::vector<std::uint32_t> free;
};

// One frame's place in the history; free again when destroyed.
class TemporalSlot {
public:
    explicit TemporalSlot(std::shared_ptr<TemporalHistory> history);
    ~TemporalSlot() { history_->free.push_back(index_); }
    TemporalSlot(const TemporalSlot&) = delete;
    TemporalSlot& operator=(const TemporalSlot&) = delete;

    const std::shared_ptr<TemporalHistory>& history() const {
        return history_;
    }
    std::uint32_t index() const { return index_; }

private:
    std::shared_ptr<TemporalHistory> history_;
    std::uint32_t index_ = 0;
};

struct TemporalFrameCache {
    std::unique_ptr<TemporalSlot> slot;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t channels = 0;
};

class TemporalGpu {
public:
    TemporalGpu(
        VulkanContext& context,
        GpuModel& weights,
        VulkanOperators& operators,
        const ModelConfig& config);

    FeatureMap forward(
        std::uint32_t module_index,
        FeatureMap&& input);
    FeatureMap forward_stream(
        std::uint32_t module_index,
        FeatureMap&& input,
        const std::vector<const TemporalFrameCache*>& history,
        TemporalFrameCache& output_cache);

private:
    FeatureMap forward_impl(
        std::uint32_t module_index,
        FeatureMap&& input,
        const std::vector<const TemporalFrameCache*>* history,
        TemporalFrameCache* output_cache);
    const VulkanBuffer& weight(const std::string& name) const;
    std::string prefix(std::uint32_t module_index) const;

    VulkanContext& context_;
    GpuModel& weights_;
    VulkanOperators& operators_;
    VulkanBuffer zero_bias_;
    VulkanPipeline group_norm_;
    VulkanPipeline transpose_;
    VulkanPipeline position_;
    VulkanPipeline position_offset_;
    VulkanPipeline attention_;
    VulkanPipeline attention_stream_;
    VulkanPipeline geglu_;
    VulkanPipeline output_;
    std::array<std::shared_ptr<TemporalHistory>, 4> histories_;
    std::array<std::array<VulkanBuffer, 2>, 4> query_position_;
    std::array<std::array<VulkanBuffer, 2>, 4> key_value_position_;
    std::array<std::array<VulkanBuffer, 2>, 4> key_value_weight_;
};

}  // namespace vda_native
