#include "dpt_gpu.h"
#include "temporal_gpu.h"
#include "inferbridge/native_harness_precision.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace vda_native {
namespace {

std::uint64_t elements(
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t channels) {
    return std::uint64_t(width) * height * channels;
}

const VulkanBuffer& weight(
    const GpuModel& model,
    const std::string& name) {
    return model.tensor(name).buffer;
}

}  // namespace

VdaGpuDpt::VdaGpuDpt(
    VulkanContext& context,
    GpuModel& weights,
    VulkanOperators& operators,
    const ModelConfig& config)
    : context_(context),
      weights_(weights),
      operators_(operators),
      zero_bias_(context.create_device_buffer(sizeof(float))),
      temporal_(std::make_unique<TemporalGpu>(
          context, weights, operators, config)) {
    const float zero = 0.0f;
    context_.upload(zero_bias_, &zero, sizeof(zero));
    embedding_ = config.embedding;
    features_ = config.features;
    std::copy(
        config.project_channels.begin(), config.project_channels.end(),
        project_channels_);
    convolution_half_weight_ = weights_.select_fp16(false);
}

VdaGpuDpt::~VdaGpuDpt() = default;

const VulkanBuffer& VdaGpuDpt::selected_weight(
    const std::string& name) const {
    const GpuTensor& tensor = weights_.tensor(name);
    return convolution_half_weight_
        ? tensor.half_buffer
        : tensor.buffer;
}

FeatureMap VdaGpuDpt::conv(
    const FeatureMap& input,
    const std::string& weight_name,
    const std::string& bias_name,
    std::uint32_t output_channels,
    std::uint32_t kernel,
    std::uint32_t stride,
    std::uint32_t padding,
    bool has_bias,
    std::uint32_t activation,
    const VulkanBuffer* residual) {
    const std::uint32_t output_width =
        (input.width + 2 * padding - kernel) / stride + 1;
    const std::uint32_t output_height =
        (input.height + 2 * padding - kernel) / stride + 1;
    FeatureMap output{
        context_.create_device_buffer(
            std::uint64_t(input.frames) *
            elements(output_width, output_height, output_channels) *
            sizeof(float)),
        output_width,
        output_height,
        output_channels,
        input.frames,
    };
    const GpuTensor& convolution_weight =
        weights_.tensor(weight_name);
    operators_.conv2d(
        output.buffer,
        input.buffer,
        convolution_half_weight_
            ? convolution_weight.half_buffer
            : convolution_weight.buffer,
        has_bias ? weight(weights_, bias_name) : zero_bias_,
        input.width,
        input.height,
        input.channels,
        output_channels,
        kernel,
        stride,
        padding,
        has_bias,
        convolution_half_weight_,
        input.frames,
        activation,
        residual);
    return output;
}

FeatureMap VdaGpuDpt::residual_unit(
    FeatureMap&& input,
    const std::string& prefix) {
    FeatureMap output = conv(
        input,
        prefix + ".conv1.weight",
        prefix + ".conv1.bias",
        input.channels,
        3,
        1,
        1,
        true,
        ConvolutionKernels::input_relu | ConvolutionKernels::output_relu);
    return conv(
        output,
        prefix + ".conv2.weight",
        prefix + ".conv2.bias",
        input.channels,
        3,
        1,
        1,
        true,
        0,
        &input.buffer);
}

FeatureMap VdaGpuDpt::fusion(
    FeatureMap&& path,
    FeatureMap&& skip,
    const std::string& prefix,
    std::uint32_t output_width,
    std::uint32_t output_height) {
    if (skip.buffer.handle() != VK_NULL_HANDLE) {
        FeatureMap processed_skip =
            residual_unit(std::move(skip), prefix + ".resConfUnit1");
        const std::uint32_t count =
            static_cast<std::uint32_t>(
                std::uint64_t(path.frames) *
                elements(path.width, path.height, path.channels));
        operators_.add(
            path.buffer, path.buffer, processed_skip.buffer, count);
    }
    path = residual_unit(
        std::move(path), prefix + ".resConfUnit2");
    FeatureMap resized{
        context_.create_device_buffer(
            std::uint64_t(path.frames) *
            elements(output_width, output_height, features_) *
            sizeof(float)),
        output_width,
        output_height,
        features_,
        path.frames,
    };
    operators_.bilinear_align_true(
        resized.buffer,
        path.buffer,
        path.width,
        path.height,
        output_width,
        output_height,
        features_,
        path.frames);
    return conv(
        std::move(resized),
        prefix + ".out_conv.weight",
        prefix + ".out_conv.bias",
        features_,
        1,
        1,
        0,
        true);
}

FeatureMap VdaGpuDpt::forward(EncoderOutput&& encoded) {
    return forward_impl(std::move(encoded), nullptr, nullptr);
}

FeatureMap VdaGpuDpt::forward_stream(
    EncoderOutput&& encoded,
    const std::vector<const TemporalFrameCache*> history[4],
    TemporalFrameCache* output_cache[4]) {
    return forward_impl(
        std::move(encoded), history, output_cache);
}

FeatureMap VdaGpuDpt::forward_impl(
    EncoderOutput&& encoded,
    const std::vector<const TemporalFrameCache*>* history,
    TemporalFrameCache* const* output_cache) {
    if (encoded.features.size() != 4 ||
        encoded.embedding != embedding_ ||
        encoded.frames == 0 ||
        (history &&
         (!output_cache || !output_cache[0] || !output_cache[1] ||
          !output_cache[2] || !output_cache[3]))) {
        throw std::invalid_argument("invalid DPT encoder output");
    }
    FeatureMap layers[4];
    const auto run_projections = [&] {
        for (std::uint32_t index = 0; index < 4; ++index) {
            context_.batch([&] {
            FeatureMap projected{
                context_.create_device_buffer(
                    elements(
                        encoded.patch_width,
                        encoded.patch_height,
                        project_channels_[index]) *
                    encoded.frames *
                    sizeof(float)),
                encoded.patch_width,
                encoded.patch_height,
                project_channels_[index],
                encoded.frames,
            };
            const std::string prefix =
                "head.projects." + std::to_string(index);
            operators_.project_tokens(
                projected.buffer,
                encoded.features[index],
                selected_weight(prefix + ".weight"),
                weight(weights_, prefix + ".bias"),
                encoded.patch_width,
                encoded.patch_height,
                embedding_,
                project_channels_[index],
                convolution_half_weight_,
                encoded.frames);
            if (index < 2) {
                const std::uint32_t kernel = index == 0 ? 4 : 2;
                FeatureMap resized{
                    context_.create_device_buffer(
                        elements(
                            projected.width * kernel,
                            projected.height * kernel,
                            projected.channels) *
                        projected.frames *
                        sizeof(float)),
                    projected.width * kernel,
                    projected.height * kernel,
                    projected.channels,
                    projected.frames,
                };
                const std::string resize =
                    "head.resize_layers." + std::to_string(index);
                operators_.conv_transpose_nonoverlap(
                    resized.buffer,
                    projected.buffer,
                    selected_weight(resize + ".weight"),
                    weight(weights_, resize + ".bias"),
                    projected.width,
                    projected.height,
                    projected.channels,
                    projected.channels,
                    kernel,
                    convolution_half_weight_,
                    projected.frames);
                layers[index] = std::move(resized);
            } else if (index == 2) {
                layers[index] = std::move(projected);
            } else {
                layers[index] = conv(
                    std::move(projected),
                    "head.resize_layers.3.weight",
                    "head.resize_layers.3.bias",
                    project_channels_[3],
                    3,
                    2,
                    1,
                    true);
            }
            });
        }
    };
    if (std::uint64_t(encoded.frames) * encoded.tokens > 2000) {
        run_projections();
    } else {
        context_.batch(run_projections);
    }
    context_.batch([&] {
        if (history) {
            layers[2] = temporal_->forward_stream(
                0, std::move(layers[2]),
                history[0], *output_cache[0]);
            layers[3] = temporal_->forward_stream(
                1, std::move(layers[3]),
                history[1], *output_cache[1]);
        } else {
            layers[2] =
                temporal_->forward(0, std::move(layers[2]));
            layers[3] =
                temporal_->forward(1, std::move(layers[3]));
        }
    });

    FeatureMap refined[4];
    FeatureMap path;
    FeatureMap depth;
    const auto run_head = [&] {
    context_.batch([&] {
        for (std::uint32_t index = 0; index < 4; ++index) {
            const std::string prefix =
                "head.scratch.layer" + std::to_string(index + 1) +
                "_rn.weight";
            refined[index] = conv(
                std::move(layers[index]),
                prefix,
                "",
                features_,
                3,
                1,
                1,
                false);
        }
    });

    context_.batch([&] {
        path = fusion(
            std::move(refined[3]),
            FeatureMap{},
            "head.scratch.refinenet4",
            refined[2].width,
            refined[2].height);
        path = history
            ? temporal_->forward_stream(
                2, std::move(path),
                history[2], *output_cache[2])
            : temporal_->forward(2, std::move(path));
    });
    context_.batch([&] {
        path = fusion(
            std::move(path),
            std::move(refined[2]),
            "head.scratch.refinenet3",
            refined[1].width,
            refined[1].height);
        path = history
            ? temporal_->forward_stream(
                3, std::move(path),
                history[3], *output_cache[3])
            : temporal_->forward(3, std::move(path));
    });
    context_.batch([&] {
        path = fusion(
            std::move(path),
            std::move(refined[1]),
            "head.scratch.refinenet2",
            refined[0].width,
            refined[0].height);
    });
    context_.batch([&] {
        path = fusion(
            std::move(path),
            std::move(refined[0]),
            "head.scratch.refinenet1",
            refined[0].width * 2,
            refined[0].height * 2);
    });

    context_.batch([&] {
        path = conv(
            std::move(path),
            "head.scratch.output_conv1.weight",
            "head.scratch.output_conv1.bias",
            features_ / 2,
            3,
            1,
            1,
            true);
        FeatureMap full{
            context_.create_device_buffer(
                elements(
                    encoded.patch_width * 14,
                    encoded.patch_height * 14,
                    features_ / 2) *
                encoded.frames *
                sizeof(float)),
            encoded.patch_width * 14,
            encoded.patch_height * 14,
            features_ / 2,
            encoded.frames,
        };
        operators_.bilinear_align_true(
            full.buffer,
            path.buffer,
            path.width,
            path.height,
            full.width,
            full.height,
            full.channels,
            full.frames);
        full = conv(
            std::move(full),
            "head.scratch.output_conv2.0.weight",
            "head.scratch.output_conv2.0.bias",
            32,
            3,
            1,
            1,
            true,
            ConvolutionKernels::output_relu);
        depth = conv(
            std::move(full),
            "head.scratch.output_conv2.2.weight",
            "head.scratch.output_conv2.2.bias",
            1,
            1,
            1,
            0,
            true,
            ConvolutionKernels::output_relu);
    });
    };
    if (std::uint64_t(encoded.frames) * encoded.tokens > 2000) {
        run_head();
    } else {
        context_.batch(run_head);
    }
    return depth;
}

}  // namespace vda_native
