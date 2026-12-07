layout(local_size_x = 128) in;

layout(set = 0, binding = 0, std430) readonly buffer GateWeight { uint gateWords[]; };
layout(set = 0, binding = 1, std430) readonly buffer UpWeight { uint upWords[]; };
layout(set = 0, binding = 2, std430) readonly buffer Input { float inputValue[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float outputValue[]; };
layout(set = 0, binding = 4, std430) readonly buffer GateScale { float gateScales[]; };
layout(set = 0, binding = 5, std430) readonly buffer UpScale { float upScales[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; } p;

float fp16(float value) {
    return unpackHalf2x16(packHalf2x16(vec2(value, 0.0))).x;
}

float swiglu(float gate, float up) {
    gate = fp16(gate);
    return fp16(fp16(gate / (1.0 + exp(-gate))) * fp16(up));
}

#ifdef MOSS_CPU_GATE_FOUR
void main() {
    const uint subgroups = gl_WorkGroupSize.x / gl_SubgroupSize;
    const uint row = (gl_WorkGroupID.x * subgroups + gl_SubgroupID) * 4u;
    if (row >= p.rows) return;

#ifdef MOSS_CPU_GATE_COLUMNS
    const uint words = MOSS_CPU_GATE_COLUMNS / uint(MOSS_PACK);
#else
    const uint words = 1536u / uint(MOSS_PACK);
#endif
    const uint first = row * words;
    const uint second = first + words;
    vec4 sums = vec4(0), other = vec4(0);
    for (uint word = gl_SubgroupInvocationID; word < words; word += gl_SubgroupSize) {
        const uint k = word * uint(MOSS_PACK);
        {
        ivec4 values = ivec4(gateWords[first + word], gateWords[second + word],
                             upWords[first + word], upWords[second + word]);
        sums = fma(vec4(bitfieldExtract(values, 0, 8)), vec4(inputValue[k + 0u]), sums);
        sums = fma(vec4(bitfieldExtract(values, 8, 8)), vec4(inputValue[k + 1u]), sums);
        sums = fma(vec4(bitfieldExtract(values, 16, 8)), vec4(inputValue[k + 2u]), sums);
        sums = fma(vec4(bitfieldExtract(values, 24, 8)), vec4(inputValue[k + 3u]), sums);
        }
        {
        ivec4 values = ivec4(gateWords[first + words * 2u + word], gateWords[second + words * 2u + word],
                             upWords[first + words * 2u + word], upWords[second + words * 2u + word]);
        other = fma(vec4(bitfieldExtract(values, 0, 8)), vec4(inputValue[k + 0u]), other);
        other = fma(vec4(bitfieldExtract(values, 8, 8)), vec4(inputValue[k + 1u]), other);
        other = fma(vec4(bitfieldExtract(values, 16, 8)), vec4(inputValue[k + 2u]), other);
        other = fma(vec4(bitfieldExtract(values, 24, 8)), vec4(inputValue[k + 3u]), other);
        }
    }
    vec4 totals = vec4(subgroupAdd(sums.x), subgroupAdd(sums.y), subgroupAdd(sums.z), subgroupAdd(sums.w));
    vec4 extra = vec4(subgroupAdd(other.x), subgroupAdd(other.y), subgroupAdd(other.z), subgroupAdd(other.w));
    if (subgroupElect()) {
        totals *= vec4(gateScales[row], gateScales[row + 1u], upScales[row], upScales[row + 1u]);
        extra *= vec4(gateScales[row + 2u], gateScales[row + 3u], upScales[row + 2u], upScales[row + 3u]);
        outputValue[row] = swiglu(totals.x, totals.z);
        outputValue[row + 1u] = swiglu(totals.y, totals.w);
        outputValue[row + 2u] = swiglu(extra.x, extra.z);
        outputValue[row + 3u] = swiglu(extra.y, extra.w);
    }
}
#else
void main() {
    const uint subgroups = gl_WorkGroupSize.x / gl_SubgroupSize;
    const uint row = (gl_WorkGroupID.x * subgroups + gl_SubgroupID) * 2u;
    if (row >= p.rows) return;

    const uint words = p.cols / uint(MOSS_PACK);
    const uint first = row * words;
    const uint second = first + words;
    vec4 sums = vec4(0);
    for (uint word = gl_SubgroupInvocationID; word < words; word += gl_SubgroupSize) {
        const uint k = word * uint(MOSS_PACK);
#if MOSS_PACK == 2
        vec2 g0 = unpackHalf2x16(gateWords[first + word]);
        vec2 g1 = unpackHalf2x16(gateWords[second + word]);
        vec2 u0 = unpackHalf2x16(upWords[first + word]);
        vec2 u1 = unpackHalf2x16(upWords[second + word]);
        sums = fma(vec4(g0.x, g1.x, u0.x, u1.x), vec4(inputValue[k]), sums);
        sums = fma(vec4(g0.y, g1.y, u0.y, u1.y), vec4(inputValue[k + 1u]), sums);
#else
        ivec4 values = ivec4(gateWords[first + word], gateWords[second + word],
                             upWords[first + word], upWords[second + word]);
        for (int byte = 0; byte < 4; ++byte) {
            sums = fma(vec4(bitfieldExtract(values, byte * 8, 8)), vec4(inputValue[k + uint(byte)]), sums);
        }
#endif
    }
    vec4 totals = vec4(subgroupAdd(sums.x), subgroupAdd(sums.y), subgroupAdd(sums.z), subgroupAdd(sums.w));
    if (subgroupElect()) {
#if MOSS_PACK == 4
        totals *= vec4(gateScales[row], gateScales[row + 1u], upScales[row], upScales[row + 1u]);
#endif
        outputValue[row] = swiglu(totals.x, totals.z);
        outputValue[row + 1u] = swiglu(totals.y, totals.w);
    }
}
#endif
