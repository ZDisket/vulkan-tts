layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) readonly buffer Scores { float scores[]; };
layout(set = 0, binding = 1, std430) readonly buffer ValueCache { uint values[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { float outputValues[]; };
#ifdef MOSS_RECORDED_POSITION
layout(set = 0, binding = 3, std430) readonly buffer Position { uint frameWords[]; };
#define VISIBLE_KEYS (frameWords[2048] + 1u)
#else
layout(push_constant) uniform Params { uint visible; } p;
#define VISIBLE_KEYS p.visible
#endif

shared float probabilities[16];
shared float historyScale;
shared float normalization;
shared float peak;

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint channel = gl_WorkGroupID.y * gl_WorkGroupSize.x + lane;
    uint head = gl_WorkGroupID.x;
    uint keyHead = (head / 2u) * 64u;
    uint scoreHead = head * VISIBLE_KEYS;
    if (lane == 0u) {
        peak = -3.402823e38;
        normalization = 0.0;
    }
    barrier();

    float accumulator = 0.0;
    for (uint base = 0u; base < VISIBLE_KEYS; base += 16u) {
        if (lane < 16u) {
            probabilities[lane] = base + lane < VISIBLE_KEYS ? scores[scoreHead + base + lane] : -3.402823e38;
        }
        barrier();
        if (lane == 0u) {
            // Preserve the original online softmax tile order and every
            // probability and normalization addition within each tile.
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
        uint count = min(16u, VISIBLE_KEYS - base);
        if (count == 16u) {
            // A full causal tile has sixteen independent value loads and a fixed FMA order.
            for (uint j = 0; j < 16u; ++j) {
                float v = unpackHalf2x16(values[(base + j) * 512u + keyHead + channel / 2u])[channel % 2u];
                accumulator = fma(probabilities[j], v, accumulator);
            }
        } else {
            for (uint j = 0; j < count; ++j) {
                float v = unpackHalf2x16(values[(base + j) * 512u + keyHead + channel / 2u])[channel % 2u];
                accumulator = fma(probabilities[j], v, accumulator);
            }
        }
        barrier();
    }
    outputValues[head * 128u + channel] = unpackHalf2x16(packHalf2x16(vec2(accumulator / normalization, 0.0))).x;
}
