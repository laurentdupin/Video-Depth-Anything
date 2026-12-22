#version 450 core
// Attention of every image position's newest frame over the frames of its
// history. One workgroup computes one head of one position. The history holds
// key and value rows of all positions, slot after slot.
#define LANES 32
layout(local_size_x = LANES, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) writeonly buffer Output {
    float data[];
} output_buffer;
layout(set = 0, binding = 1, std430) readonly buffer Query {
    float data[];
} query_buffer;
layout(set = 0, binding = 2, std430) readonly buffer History {
    float data[];
} history_buffer;
layout(set = 0, binding = 3, std430) readonly buffer Position {
    float data[];
} position_buffer;

layout(push_constant) uniform Parameters {
    uint sequences;
    // At most LANES.
    uint frames;
    uint channels;
    uint heads;
    // The slot of each frame, one byte per frame.
    uint slots[8];
} parameters;

shared float scores[LANES];

float history(uint frame, uint channel) {
    const uint row = parameters.channels * 2;
    const uint slot =
        bitfieldExtract(parameters.slots[frame / 4], int(frame % 4 * 8), 8);
    return history_buffer.data[
            (slot * parameters.sequences + gl_WorkGroupID.x) * row +
                channel] +
        position_buffer.data[frame * row + channel];
}

void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint head_channels = parameters.channels / parameters.heads;
    const uint first = gl_WorkGroupID.y * head_channels;
    const uint query_row = gl_WorkGroupID.x * parameters.channels + first;
    if (lane < parameters.frames) {
        float score = 0.0;
        for (uint inner = 0; inner < head_channels; ++inner) {
            score += query_buffer.data[query_row + inner] *
                history(lane, first + inner);
        }
        scores[lane] = score * inversesqrt(float(head_channels));
    }
    barrier();
    if (lane >= head_channels) return;
    float maximum = -3.402823466e+38;
    for (uint frame = 0; frame < parameters.frames; ++frame) {
        maximum = max(maximum, scores[frame]);
    }
    float weights[LANES];
    float denominator = 0.0;
    for (uint frame = 0; frame < parameters.frames; ++frame) {
        weights[frame] = exp(scores[frame] - maximum);
        denominator += weights[frame];
    }
    for (uint channel = lane; channel < head_channels; channel += LANES) {
        float result = 0.0;
        for (uint frame = 0; frame < parameters.frames; ++frame) {
            result += weights[frame] / denominator *
                history(frame, parameters.channels + first + channel);
        }
        output_buffer.data[query_row + channel] = result;
    }
}
