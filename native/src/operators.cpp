#include "operators.h"

#include <inferbridge/vulkan/operators/convolution_shaders.h>
#include <inferbridge/vulkan/operators/attention_shaders.h>
#include <inferbridge/vulkan/operators/linear_shaders.h>
#include "add_scaled_spv.h"
#include "add_spv.h"
#include "add_position_spv.h"
#include "bilinear_align_true_spv.h"
#include "bilinear_align_true_image_spv.h"
#include "gelu_spv.h"
#include "layer_norm_spv.h"
#include "linear_spv.h"
#include "linear16_spv.h"
#include "linear_vec4_spv.h"
#include "linear_vec8_spv.h"
#include "linear_vec16_spv.h"
#include "inferbridge/native_harness_precision.h"
#include "prepare_tokens_spv.h"
#include "position_bicubic_spv.h"
#include "project_tokens_spv.h"
#include "project_tokens_half_spv.h"
#include "relu_spv.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace vda_native {
#include <inferbridge/vulkan/operators/patch_embedding.h>
namespace {

std::uint32_t divide_up(std::uint32_t value, std::uint32_t divisor) {
    return (value + divisor - 1) / divisor;
}


void require_bytes(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float) ||
        buffer.size() < elements * sizeof(float)) {
        throw std::invalid_argument(
            std::string(name) + " Vulkan buffer is too small");
    }
}

void require_half_elements(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    const std::uint64_t words = (elements + 1) / 2;
    if (words > std::numeric_limits<std::uint64_t>::max() /
            sizeof(std::uint32_t) ||
        buffer.size() < words * sizeof(std::uint32_t)) {
        throw std::invalid_argument(
            std::string(name) + " packed-half Vulkan buffer is too small");
    }
}

}  // namespace

VulkanOperators::VulkanOperators(VulkanContext& context)
    : context_(context),
      convolution_(context, INFERBRIDGE_CONVOLUTION_SHADERS(vda)),
      linear_kernels_(context, INFERBRIDGE_LINEAR_SHADERS(vda)),
      attention_kernels_(context, INFERBRIDGE_ATTENTION_SHADERS(vda)),
      linear_(context.create_pipeline(
          vda_linear_spv, vda_linear_spv_size, 4, 12)),
      linear16_(context.create_pipeline(
          vda_linear16_spv, vda_linear16_spv_size, 4, 12)),
      linear_vec4_(context.create_pipeline(
          vda_linear_vec4_spv,
          vda_linear_vec4_spv_size,
          4,
          12)),
      linear_vec8_(context.create_pipeline(
          vda_linear_vec8_spv,
          vda_linear_vec8_spv_size,
          4,
          12)),
      linear_vec16_(context.create_pipeline(
          vda_linear_vec16_spv,
          vda_linear_vec16_spv_size,
          4,
          12)),
      gelu_(context.create_pipeline(
          vda_gelu_spv, vda_gelu_spv_size, 2, 4)),
      layer_norm_(context.create_pipeline(
          vda_layer_norm_spv, vda_layer_norm_spv_size, 4, 12)),
      add_scaled_(context.create_pipeline(
          vda_add_scaled_spv, vda_add_scaled_spv_size, 4, 8)),
      prepare_tokens_(context.create_pipeline(
          vda_prepare_tokens_spv,
          vda_prepare_tokens_spv_size,
          2,
          sizeof(PatchRowsParameters))),
      position_bicubic_(context.create_pipeline(
          vda_position_bicubic_spv,
          vda_position_bicubic_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          },
          0)),
      add_position_(context.create_pipeline(
          vda_add_position_spv,
          vda_add_position_spv_size,
          4,
          20)),
      add_(context.create_pipeline(
          vda_add_spv, vda_add_spv_size, 3, 4)),
      project_tokens_(context.create_pipeline(
          vda_project_tokens_spv,
          vda_project_tokens_spv_size,
          4,
          20)),
      project_tokens_half_(context.create_pipeline(
          vda_project_tokens_half_spv,
          vda_project_tokens_half_spv_size,
          4,
          20)),
      bilinear_align_true_(context.create_pipeline(
          vda_bilinear_align_true_spv,
          vda_bilinear_align_true_spv_size,
          2,
          24)),
      bilinear_align_true_image_(context.create_pipeline(
          vda_bilinear_align_true_image_spv,
          vda_bilinear_align_true_image_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          },
          16)),
      relu_(context.create_pipeline(
          vda_relu_spv, vda_relu_spv_size, 2, 4)) {
    linear_.set_debug_name("linear");
    linear16_.set_debug_name("linear16");
    linear_vec4_.set_debug_name("linear_vec4");
    linear_vec8_.set_debug_name("linear_vec8");
    linear_vec16_.set_debug_name("linear_vec16");
    gelu_.set_debug_name("gelu");
    layer_norm_.set_debug_name("layer_norm");
    add_scaled_.set_debug_name("add_scaled");
    prepare_tokens_.set_debug_name("prepare_tokens");
    position_bicubic_.set_debug_name("position_bicubic");
    add_position_.set_debug_name("add_position");
    add_.set_debug_name("add");
    project_tokens_.set_debug_name("project_tokens");
    project_tokens_half_.set_debug_name(
        "project_tokens_half");
    bilinear_align_true_.set_debug_name(
        "bilinear_align_true");
    bilinear_align_true_image_.set_debug_name(
        "bilinear_align_true_image");
    relu_.set_debug_name("relu");
}

#include <inferbridge/vulkan/operators/vulkan_operators_linear_int8.h>

void VulkanOperators::linear(
    VulkanBuffer& output,
    const VulkanBuffer& input,
    const VulkanBuffer& weight,
    const VulkanBuffer& bias,
    std::uint32_t rows,
    std::uint32_t input_columns,
    std::uint32_t output_columns,
    bool gelu,
    bool block16,
    bool half_weight) {
    if (rows == 0 || input_columns == 0 || output_columns == 0) {
        throw std::invalid_argument("linear dimensions cannot be zero");
    }
    require_bytes(input, std::uint64_t(rows) * input_columns, "input");
    const std::uint64_t weight_elements =
        std::uint64_t(output_columns) * input_columns;
    if (half_weight) {
        require_half_elements(weight, weight_elements, "weight");
    } else {
        require_bytes(weight, weight_elements, "weight");
    }
    require_bytes(bias, output_columns, "bias");
    require_bytes(
        output, std::uint64_t(rows) * output_columns, "output");
    if (half_weight) {
        linear_kernels_.multiply_half(
            output, input, weight, bias, rows, input_columns, output_columns,
            gelu);
        return;
    }
    struct Parameters {
        std::uint32_t rows;
        std::uint32_t input_columns;
        std::uint32_t output_columns;
    } parameters{rows, input_columns, output_columns};
    const bool vectorized = input_columns % 4u == 0u;
    VulkanPipeline& pipeline = vectorized
        ? linear_vec8_
        : (block16 ? linear16_ : linear_);
    context_.dispatch(
        pipeline,
        {&output, &input, &weight, &bias},
        &parameters,
        sizeof(parameters),
        vectorized
            ? divide_up(divide_up(output_columns, 4), 16)
            : divide_up(divide_up(output_columns, 4), 8),
        vectorized
            ? divide_up(divide_up(rows, 7), 8)
            : divide_up(divide_up(rows, 4), 8));
    if (gelu) {
        struct GeluParameters {
            std::uint32_t count;
        } gelu_parameters{rows * output_columns};
        context_.dispatch(
            gelu_,
            {&output, &output},
            &gelu_parameters,
            sizeof(gelu_parameters),
            divide_up(gelu_parameters.count, 256));
    }
}

#include <inferbridge/vulkan/operators/vulkan_operators_layer_norm_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add_scaled.h>

#include <inferbridge/vulkan/operators/vulkan_operators_attention_head64.h>

#include <inferbridge/vulkan/operators/vulkan_operators_prepare_tokens.h>

#include <inferbridge/vulkan/operators/vulkan_operators_project_tokens_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv2d.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv_transpose_nonoverlap.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_image.h>

#include <inferbridge/vulkan/operators/vulkan_operators_relu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add.h>

}  // namespace vda_native
