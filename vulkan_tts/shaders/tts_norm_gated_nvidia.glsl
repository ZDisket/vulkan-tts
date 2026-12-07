layout(local_size_x = 256u) in;

layout(set = 0, binding = 0, std430) readonly buffer GateWeight { uvec4 gateVec[]; };
layout(set = 0, binding = 1, std430) readonly buffer UpWeight { uvec4 upVec[]; };
layout(set = 0, binding = 2, std430) readonly buffer InputX { float inputX[]; };
layout(set = 0, binding = 3, std430) readonly buffer NormW { float normWeight[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Output { float outputValue[]; };
layout(set = 0, binding = 5, std430) readonly buffer GateScale { float gateScales[]; };
layout(set = 0, binding = 6, std430) readonly buffer UpScale { float upScales[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; } p;

#include "tts_norm_shared.glsl"

void main() {
    computeNormToShared(p.cols, false, false);
    const uint row = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    if (row >= p.rows) return;
    const uint elemsPerVec = uint(MOSS_GEMV_PACK) * 4u;
    const uint vecs = p.cols / elemsPerVec;
    const uint off = row * vecs;
    vec2 s0 = vec2(0.0);
    vec2 s1 = vec2(0.0);
    for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
        uvec4 g = gateVec[off + v];
        uvec4 u = upVec[off + v];
        uint idx = smemIdx(v * elemsPerVec);
#if MOSS_GEMV_PACK == 2
        vec2 ga = unpackHalf2x16(g.x); vec2 ua = unpackHalf2x16(u.x);
        s0 = fma(vec2(ga.x, ua.x), vec2(s_in[idx + 0u]), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(s_in[idx + 1u]), s1);
        ga = unpackHalf2x16(g.y); ua = unpackHalf2x16(u.y);
        s0 = fma(vec2(ga.x, ua.x), vec2(s_in[idx + 2u]), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(s_in[idx + 3u]), s1);
        ga = unpackHalf2x16(g.z); ua = unpackHalf2x16(u.z);
        s0 = fma(vec2(ga.x, ua.x), vec2(s_in[idx + 4u]), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(s_in[idx + 5u]), s1);
        ga = unpackHalf2x16(g.w); ua = unpackHalf2x16(u.w);
        s0 = fma(vec2(ga.x, ua.x), vec2(s_in[idx + 6u]), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(s_in[idx + 7u]), s1);
#else
        ivec2 w = ivec2(g.x, u.x);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(s_in[idx + 0u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(s_in[idx + 1u]), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(s_in[idx + 2u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(s_in[idx + 3u]), s1);
        w = ivec2(g.y, u.y);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(s_in[idx + 4u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(s_in[idx + 5u]), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(s_in[idx + 6u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(s_in[idx + 7u]), s1);
        w = ivec2(g.z, u.z);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(s_in[idx + 8u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(s_in[idx + 9u]), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(s_in[idx + 10u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(s_in[idx + 11u]), s1);
        w = ivec2(g.w, u.w);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(s_in[idx + 12u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(s_in[idx + 13u]), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(s_in[idx + 14u]), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(s_in[idx + 15u]), s1);
#endif
    }
    vec2 total = s0 + s1;
    float gate = subgroupAdd(total.x);
    float up = subgroupAdd(total.y);
    if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
        gate *= gateScales[row];
        up *= upScales[row];
#endif
        gate = fp16(gate);
        outputValue[row] = fp16(fp16(gate / (1.0 + exp(-gate))) * fp16(up));
    }
}
