layout(local_size_x = 8) in;
layout(set = 0, binding = 0, std430) readonly buffer Query { float q[]; };
layout(set = 0, binding = 1, std430) readonly buffer KeyCache { uint keys[]; };
layout(set = 0, binding = 2, std430) readonly buffer ValueCache { uint values[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float outputValues[]; };
#ifdef MOSS_CPU_PREFILL_ATTENTION
layout(set = 0, binding = 4, std430) buffer ExceptionalOutput { uint exceptional; };
#endif
layout(push_constant) uniform Params { uint start; } p;

float fp16(float value) {
    return unpackHalf2x16(packHalf2x16(vec2(value, 0.0))).x;
}

void main() {
    const uint lanes = gl_SubgroupSize;
    if (lanes != 4u && lanes != 8u) return;
#ifdef MOSS_CPU_PREFILL_ATTENTION
    const uint headGroup = gl_WorkGroupID.y;
    const uint token = gl_WorkGroupID.x;
#else
    const uint headGroup = gl_WorkGroupID.x;
    const uint token = gl_WorkGroupID.y;
#endif
    const uint head = headGroup * (gl_WorkGroupSize.x / lanes) + gl_SubgroupID;
    const uint lane = gl_SubgroupInvocationID;
    const uint queryBase = token * 2048u + head * 128u;
    const uint keyHead = (head / 2u) * 64u;
    const uint visible = p.start + token + 1u;
    const uint pairsPerLane = 64u / lanes;
    const uint dotLanes = 8u / lanes;
    vec2 query[16];
    vec2 accumulator[16];
    for (uint i = 0u; i < pairsPerLane; ++i) {
        const uint index = queryBase + 2u * (lane + i * lanes);
        query[i] = vec2(q[index], q[index + 1u]);
        accumulator[i] = vec2(0.0);
    }

    float peak = -3.402823e38;
    float normalization = 0.0;
    for (uint base = 0u; base < visible; base += 16u) {
        const uint count = min(16u, visible - base);
        float probabilities[16];
        for (uint slot = 0u; slot < 16u; ++slot) {
            if (slot < count) {
                const uint offset = (base + slot) * 512u + keyHead;
                float lower = 0.0, upper = 0.0;
                for (uint stripe = 0u; stripe < 8u; ++stripe) {
                    const uint index = offset + lane + stripe * 8u;
                    const vec2 a = unpackHalf2x16(keys[index]);
                    const vec2 q0 = query[stripe * dotLanes];
                    lower = fma(q0.x, a.x, lower);
                    lower = fma(q0.y, a.y, lower);
                    if (dotLanes == 2u) {
                        const vec2 b = unpackHalf2x16(keys[index + 4u]);
                        const vec2 q1 = query[stripe * dotLanes + 1u];
                        upper = fma(q1.x, b.x, upper);
                        upper = fma(q1.y, b.y, upper);
                    }
                }
                // Keep the portable shader's eight left-to-right additions.
                float dot = 0.0;
                for (uint j = 0u; j < 8u; ++j) {
                    dot += subgroupShuffle(j < lanes ? lower : upper, j % lanes);
                }
                probabilities[slot] = dot * 0.0883883476;
            } else {
                probabilities[slot] = -3.402823e38;
            }
        }
        float newPeak = peak;
        for (uint j = 0u; j < 16u; ++j) newPeak = max(newPeak, probabilities[j]);
        const float historyScale = exp(peak - newPeak);
        normalization *= historyScale;
        for (uint j = 0u; j < 16u; ++j) {
            const float probability = exp(probabilities[j] - newPeak);
            probabilities[j] = probability;
            normalization += probability;
        }
        peak = newPeak;

        for (uint i = 0u; i < pairsPerLane; ++i) {
            vec2 value = accumulator[i] * historyScale;
            const uint pair = keyHead + lane + i * lanes;
            for (uint j = 0u; j < count; ++j) {
                const vec2 item = unpackHalf2x16(values[(base + j) * 512u + pair]);
                value = fma(vec2(probabilities[j]), item, value);
            }
            accumulator[i] = value;
        }
    }
#ifdef MOSS_CPU_PREFILL_ATTENTION
    bool nonfinite = false;
#endif
    for (uint i = 0u; i < pairsPerLane; ++i) {
        const uint index = queryBase + 2u * (lane + i * lanes);
        const vec2 result = accumulator[i] / normalization;
#ifdef MOSS_CPU_PREFILL_ATTENTION
        const float lower = fp16(result.x), upper = fp16(result.y);
        outputValues[index] = lower;
        outputValues[index + 1u] = upper;
        nonfinite = nonfinite || (floatBitsToUint(lower) & 0x7f800000u) == 0x7f800000u ||
                    (floatBitsToUint(upper) & 0x7f800000u) == 0x7f800000u;
#else
        outputValues[index] = fp16(result.x);
        outputValues[index + 1u] = fp16(result.y);
#endif
    }
#ifdef MOSS_CPU_PREFILL_ATTENTION
    if (nonfinite) atomicOr(exceptional, 1u);
#endif
}
