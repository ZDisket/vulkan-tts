#extension GL_KHR_shader_subgroup_arithmetic : require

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

void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint channel = gl_WorkGroupID.y * gl_WorkGroupSize.x + lane;
    const uint head = gl_WorkGroupID.x;
    const uint keyHead = (head >> 1u) * 64u;
    const uint scoreHead = head * VISIBLE_KEYS;
    const uint vCol = keyHead + (channel >> 1u);
    const uint vHalf = channel & 1u;

    float peak = -3.402823e38;
    float normalization = 0.0;
    float accumulator = 0.0;

    for (uint base = 0u; base < VISIBLE_KEYS; base += 16u) {
        const float sc = (lane < 16u && base + lane < VISIBLE_KEYS) ? scores[scoreHead + base + lane] : -3.402823e38;
        const float tilePeak = subgroupMax(sc);
        const float newPeak = max(peak, tilePeak);
        const float rescale = (peak > -3.0e38) ? exp(peak - newPeak) : 0.0;
        const float w = (lane < 16u && base + lane < VISIBLE_KEYS) ? exp(sc - newPeak) : 0.0;
        const float tileSum = subgroupAdd(w);
        if (lane < 16u) {
            probabilities[lane] = w;
        }
        barrier();

        normalization = normalization * rescale + tileSum;
        peak = newPeak;
        accumulator *= rescale;
        const uint count = min(16u, VISIBLE_KEYS - base);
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
    outputValues[head * 128u + channel] = accumulator / normalization;
}
