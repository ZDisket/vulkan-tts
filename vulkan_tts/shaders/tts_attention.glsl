layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) readonly buffer Query { float q[]; };
layout(set = 0, binding = 1, std430) readonly buffer KeyCache { uint keys[]; };
layout(set = 0, binding = 2, std430) readonly buffer ValueCache { uint values[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float outputValues[]; };
layout(push_constant) uniform Params { uint start; } p;
#include "tts_frame_position.glsl"

shared float query[128];
shared float partial[128];
shared float probabilities[16];
shared float historyScale;
shared float normalization;
shared float peak;

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint head = gl_WorkGroupID.x;
    uint token = gl_WorkGroupID.y;
    uint qIndex = token * 2048u + head * 128u + lane;
    uint keyHead = (head / 2u) * 64u;
    uint visible = FRAME_START + token + 1u;
    query[lane] = q[qIndex];
    if (lane == 0u) {
        peak = -3.402823e38;
        normalization = 0.0;
    }
    barrier();

    float accumulator = 0.0;
    for (uint base = 0; base < visible; base += 16u) {
        uint key = base + lane / 8u;
        uint dotLane = lane % 8u;
        float contribution = 0.0;
        if (key < visible) {
#ifdef MOSS_FIXED_ATTENTION_TILES
            for (uint stripe = 0u; stripe < 8u; ++stripe) {
                uint pair = dotLane + 8u * stripe;
#else
            for (uint pair = dotLane; pair < 64u; pair += 8u) {
#endif
                vec2 k = unpackHalf2x16(keys[key * 512u + keyHead + pair]);
                contribution = fma(query[pair * 2u], k.x, contribution);
                contribution = fma(query[pair * 2u + 1u], k.y, contribution);
            }
        }
        partial[lane] = contribution;
        barrier();
        if (dotLane == 0u) {
            float dotProduct = 0.0;
            for (uint j = 0; j < 8u; ++j) dotProduct += partial[lane + j];
            probabilities[lane / 8u] = key < visible ? dotProduct * 0.0883883476 : -3.402823e38;
        }
        barrier();
        if (lane == 0u) {
            float newPeak = peak;
            for (uint j = 0; j < 16u; ++j) newPeak = max(newPeak, probabilities[j]);
            historyScale = exp(peak - newPeak);
            normalization *= historyScale;
            for (uint j = 0; j < 16u; ++j) {
                float probability = exp(probabilities[j] - newPeak);
                probabilities[j] = probability;
                normalization += probability;
            }
            peak = newPeak;
        }
        barrier();
        accumulator *= historyScale;
        uint count = min(16u, visible - base);
#ifdef MOSS_FIXED_ATTENTION_TILES
        if (count == 16u) {
            for (uint j = 0; j < 16u; ++j) {
                float v = unpackHalf2x16(values[(base + j) * 512u + keyHead + lane / 2u])[lane % 2u];
                accumulator = fma(probabilities[j], v, accumulator);
            }
        } else
#endif
        {
            for (uint j = 0; j < count; ++j) {
                float v = unpackHalf2x16(values[(base + j) * 512u + keyHead + lane / 2u])[lane % 2u];
                accumulator = fma(probabilities[j], v, accumulator);
            }
        }
        barrier();
    }
    outputValues[qIndex] = unpackHalf2x16(packHalf2x16(vec2(accumulator / normalization, 0.0))).x;
}
