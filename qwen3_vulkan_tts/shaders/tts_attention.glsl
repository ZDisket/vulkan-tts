#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle_relative : require

layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) readonly buffer Query { float q[]; };
layout(set = 0, binding = 1, std430) readonly buffer KeyCache { uint keys[]; };
layout(set = 0, binding = 2, std430) readonly buffer ValueCache { uint values[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float outputValues[]; };
layout(push_constant) uniform Params { uint start; } p;
#include "tts_frame_position.glsl"

shared float query[128];
shared float probabilities[16];
shared float historyScale;
shared float normalization;
shared float peak;

void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint head = gl_WorkGroupID.x;
    const uint token = gl_WorkGroupID.y;
    const uint qIndex = token * 2048u + head * 128u + lane;
    const uint keyHead = (head >> 1u) * 64u;
    const uint visible = FRAME_START + token + 1u;
    query[lane] = q[qIndex];
    if (lane == 0u) {
        peak = -3.402823e38;
        normalization = 0.0;
    }
    barrier();

    float accumulator = 0.0;
    const uint dotLane = lane & 7u;
    const uint vCol = keyHead + (lane >> 1u);
    const uint vHalf = lane & 1u;
    for (uint base = 0u; base < visible; base += 16u) {
        const uint key = base + (lane >> 3u);
        float contribution = 0.0;
        if (key < visible) {
            const uint kBase = key * 512u + keyHead;
            for (uint stripe = 0u; stripe < 8u; ++stripe) {
                const uint pair = dotLane + 8u * stripe;
                const vec2 k = unpackHalf2x16(keys[kBase + pair]);
                contribution = fma(query[pair * 2u], k.x, contribution);
                contribution = fma(query[pair * 2u + 1u], k.y, contribution);
            }
        }
        // 8-lane subgroup reduction (eliminates partial[128] shared memory & 1 barrier per tile!)
        contribution += subgroupShuffleDown(contribution, 4u);
        contribution += subgroupShuffleDown(contribution, 2u);
        contribution += subgroupShuffleDown(contribution, 1u);
        if (dotLane == 0u) {
            probabilities[lane >> 3u] = (key < visible) ? (contribution * 0.0883883476) : -3.402823e38;
        }
        barrier();

        // Parallel 16-lane online softmax in warp 0 (eliminates 16x serial exp() on lane 0!)
        if (lane < 32u) {
            const float sc = (lane < 16u) ? probabilities[lane] : -3.402823e38;
            const float tilePeak = subgroupMax(sc);
            const float oldPeak = peak;
            const float newPeak = max(oldPeak, tilePeak);
            const float w = (lane < 16u && base + lane < visible) ? exp(sc - newPeak) : 0.0;
            const float tileSum = subgroupAdd(w);
            if (lane < 16u) {
                probabilities[lane] = w;
            }
            if (lane == 0u) {
                const float rescale = (oldPeak > -3.0e38) ? exp(oldPeak - newPeak) : 0.0;
                historyScale = rescale;
                normalization = normalization * rescale + tileSum;
                peak = newPeak;
            }
        }
        barrier();

        accumulator *= historyScale;
        const uint count = min(16u, visible - base);
        if (count == 16u) {
            for (uint j = 0u; j < 16u; ++j) {
                const vec2 vv = unpackHalf2x16(values[(base + j) * 512u + vCol]);
                accumulator = fma(probabilities[j], vHalf == 0u ? vv.x : vv.y, accumulator);
            }
        } else {
            for (uint j = 0u; j < count; ++j) {
                const vec2 vv = unpackHalf2x16(values[(base + j) * 512u + vCol]);
                accumulator = fma(probabilities[j], vHalf == 0u ? vv.x : vv.y, accumulator);
            }
        }
        barrier();
    }
    outputValues[qIndex] = accumulator / normalization;
}
