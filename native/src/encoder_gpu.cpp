#include "encoder_gpu.h"
#include "inferbridge/native_harness_precision.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace vda_native {
namespace {

const VulkanBuffer& buffer(
    const GpuModel& weights,
    const std::string& name) {
    return weights.tensor(name).buffer;
}

std::string block_name(std::uint32_t block, const char* suffix) {
    return "pretrained.blocks." + std::to_string(block) + suffix;
}

}  // namespace

VdaGpuEncoder::VdaGpuEncoder(
    VulkanContext& context,
    GpuModel& weights,
    VulkanOperators& operators,
    const ModelConfig& config)
    : context_(context),
      weights_(weights),
      operators_(operators) {
    embedding_ = config.embedding;
    heads_ = config.heads;
    blocks_ = config.blocks;
    std::copy(config.captures.begin(), config.captures.end(), capture_);
    linear_half_weight_ = weights_.select_fp16(false);
    if (weights_.uses_int8_weights()) {
        linear_block16_ = false;
        linear_half_weight_ = false;
        weights_.retain_transformer_precision(false);
    }
    if (weights_.tensor("pretrained.cls_token").elements != embedding_ ||
        weights_.tensor("pretrained.pos_embed").elements !=
            std::uint64_t(1370) * embedding_) {
        throw std::runtime_error("encoder tensor dimensions do not match");
    }
}

const VulkanBuffer& VdaGpuEncoder::linear_weight(
    const std::string& name) const {
    const GpuTensor& tensor = weights_.tensor(name);
    return linear_half_weight_ ? tensor.half_buffer : tensor.buffer;
}

void VdaGpuEncoder::linear(
    VulkanBuffer& output, const VulkanBuffer& input,
    const std::string& weight_name, const std::string& bias_name,
    std::uint32_t rows, std::uint32_t input_columns,
    std::uint32_t output_columns, bool gelu) {
    const GpuTensor& tensor = weights_.tensor(weight_name);
    if (weights_.uses_int8_weights()) {
        operators_.linear_int8(output, input, tensor.int8_buffer,
            tensor.int8_scales, buffer(weights_, bias_name), rows,
            input_columns, output_columns, gelu);
    } else {
        operators_.linear(output, input, linear_weight(weight_name),
            buffer(weights_, bias_name), rows, input_columns,
            output_columns, gelu, linear_block16_, linear_half_weight_);
    }
}

EncoderOutput VdaGpuEncoder::forward_batch(
    const VulkanBuffer& image,
    std::uint32_t frames,
    std::uint32_t width,
    std::uint32_t height) {
    if (frames == 0 || width == 0 || height == 0 ||
        width % 14 != 0 || height % 14 != 0) {
        throw std::invalid_argument(
            "encoder dimensions must be positive multiples of 14");
    }
    const std::uint32_t patch_width = width / 14;
    const std::uint32_t patch_height = height / 14;
    const std::uint32_t tokens =
        patch_width * patch_height + 1;
    const std::uint64_t token_elements =
        std::uint64_t(frames) * tokens * embedding_;
    const VkDeviceSize token_bytes = token_elements * sizeof(float);

    VulkanBuffer current = context_.create_device_buffer(token_bytes);
    VulkanBuffer next = context_.create_device_buffer(token_bytes);
    VulkanBuffer normalized = context_.create_device_buffer(token_bytes);
    VulkanBuffer query = context_.create_device_buffer(token_bytes);
    VulkanBuffer attention = context_.create_device_buffer(token_bytes);
    VulkanBuffer qkv =
        context_.create_device_buffer(token_bytes * 3);
    VulkanBuffer hidden =
        context_.create_device_buffer(token_bytes * 4);
    context_.batch([&] {
        operators_.prepare_tokens(
            current,
            image,
            buffer(weights_, "pretrained.patch_embed.proj.weight"),
            buffer(weights_, "pretrained.patch_embed.proj.bias"),
            buffer(weights_, "pretrained.cls_token"),
            buffer(weights_, "pretrained.pos_embed"),
            width,
            height,
            embedding_,
            frames);
    });

    EncoderOutput result;
    result.features.reserve(4);
    result.frames = frames;
    result.patch_width = patch_width;
    result.patch_height = patch_height;
    result.tokens = tokens;
    result.embedding = embedding_;
    std::uint32_t capture_index = 0;

    const std::uint32_t blocks_per_submission =
        std::uint64_t(frames) * tokens > 2000 ? 4 : blocks_;
    for (std::uint32_t block_begin = 0;
         block_begin < blocks_;
         block_begin += blocks_per_submission) {
        const std::uint32_t block_end =
            std::min(blocks_, block_begin + blocks_per_submission);
        context_.batch([&, block_begin, block_end] {
        for (std::uint32_t block = block_begin;
             block < block_end;
             ++block) {
            operators_.layer_norm(
                normalized,
                current,
                buffer(weights_, block_name(block, ".norm1.weight")),
                buffer(weights_, block_name(block, ".norm1.bias")),
                frames * tokens,
                embedding_,
                1.0e-6f);
            linear(qkv, normalized,
                block_name(block, ".attn.qkv.weight"),
                block_name(block, ".attn.qkv.bias"),
                frames * tokens, embedding_, embedding_ * 3);
            operators_.attention_head64(
                attention,
                qkv,
                tokens,
                heads_,
                frames);
            linear(query, attention,
                block_name(block, ".attn.proj.weight"),
                block_name(block, ".attn.proj.bias"),
                frames * tokens, embedding_, embedding_);
            operators_.add_scaled(
                next,
                current,
                query,
                buffer(weights_, block_name(block, ".ls1.gamma")),
                static_cast<std::uint32_t>(token_elements),
                embedding_);
            std::swap(current, next);

            operators_.layer_norm(
                normalized,
                current,
                buffer(weights_, block_name(block, ".norm2.weight")),
                buffer(weights_, block_name(block, ".norm2.bias")),
                frames * tokens,
                embedding_,
                1.0e-6f);
            linear(hidden, normalized,
                block_name(block, ".mlp.fc1.weight"),
                block_name(block, ".mlp.fc1.bias"),
                frames * tokens, embedding_, embedding_ * 4, true);
            linear(query, hidden,
                block_name(block, ".mlp.fc2.weight"),
                block_name(block, ".mlp.fc2.bias"),
                frames * tokens, embedding_ * 4, embedding_);
            operators_.add_scaled(
                next,
                current,
                query,
                buffer(weights_, block_name(block, ".ls2.gamma")),
                static_cast<std::uint32_t>(token_elements),
                embedding_);
            std::swap(current, next);

            if (capture_index < 4 && block == capture_[capture_index]) {
                VulkanBuffer feature =
                    context_.create_device_buffer(token_bytes);
                operators_.layer_norm(
                    feature,
                    current,
                    buffer(weights_, "pretrained.norm.weight"),
                    buffer(weights_, "pretrained.norm.bias"),
                    frames * tokens,
                    embedding_,
                    1.0e-6f);
                result.features.push_back(std::move(feature));
                ++capture_index;
            }
        }
        });
    }
    if (result.features.size() != 4) {
        throw std::runtime_error("encoder did not produce four features");
    }
    return result;
}

EncoderOutput VdaGpuEncoder::forward(
    const VulkanBuffer& image,
    std::uint32_t frames,
    std::uint32_t width,
    std::uint32_t height) {
    if (frames == 0 || width == 0 || height == 0 ||
        width % 14 != 0 || height % 14 != 0) {
        throw std::invalid_argument(
            "encoder dimensions must be positive multiples of 14");
    }
    const std::uint32_t patch_width = width / 14;
    const std::uint32_t patch_height = height / 14;
    const std::uint32_t tokens =
        patch_width * patch_height + 1;
    const std::uint64_t score_bytes_per_frame =
        std::uint64_t(heads_) * tokens * tokens * sizeof(float);
    constexpr std::uint64_t score_budget =
        std::uint64_t(128) * 1024 * 1024;
    std::uint32_t chunk_frames = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(
            1, score_budget /
                std::max<std::uint64_t>(score_bytes_per_frame, 1)));
    chunk_frames = std::min(chunk_frames, 8u);
    if (tokens > 500) {
        chunk_frames = std::min(chunk_frames, 2u);
    }
    chunk_frames = std::min(chunk_frames, frames);
    if (chunk_frames == frames) {
        return forward_batch(image, frames, width, height);
    }

    EncoderOutput combined;
    combined.frames = frames;
    combined.patch_width = patch_width;
    combined.patch_height = patch_height;
    combined.tokens = tokens;
    combined.embedding = embedding_;
    const VkDeviceSize feature_bytes_per_frame =
        std::uint64_t(tokens) * embedding_ * sizeof(float);
    for (std::uint32_t level = 0; level < 4; ++level) {
        combined.features.push_back(
            context_.create_device_buffer(
                feature_bytes_per_frame * frames));
    }
    const VkDeviceSize image_bytes_per_frame =
        std::uint64_t(3) * width * height * sizeof(float);
    for (std::uint32_t frame_begin = 0;
         frame_begin < frames;
         frame_begin += chunk_frames) {
        const std::uint32_t count =
            std::min(chunk_frames, frames - frame_begin);
        VulkanBuffer chunk = context_.create_device_buffer(
            image_bytes_per_frame * count);
        context_.copy(
            chunk, 0, image,
            image_bytes_per_frame * frame_begin,
            image_bytes_per_frame * count);
        EncoderOutput encoded =
            forward_batch(chunk, count, width, height);
        for (std::uint32_t level = 0; level < 4; ++level) {
            context_.copy(
                combined.features[level],
                feature_bytes_per_frame * frame_begin,
                encoded.features[level],
                0,
                feature_bytes_per_frame * count);
        }
    }
    return combined;
}

}  // namespace vda_native
