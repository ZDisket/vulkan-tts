layout(local_size_x = 256u) in;

// Fused Batch=2 RMSNorm + Gate/Up SwiGLU: reads gate & up weights ONCE for both token 0 and token 1!
layout(set = 0, binding = 0, std430) readonly buffer GateWeight { uvec4 gateVec[]; };
layout(set = 0, binding = 1, std430) readonly buffer UpWeight { uvec4 upVec[]; };
layout(set = 0, binding = 2, std430) readonly buffer InputX { float inputX[]; };
layout(set = 0, binding = 3, std430) readonly buffer NormW { float normWeight[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Output { float outputValue[]; };
layout(set = 0, binding = 5, std430) readonly buffer GateScale { float gateScales[]; };
layout(set = 0, binding = 6, std430) readonly buffer UpScale { float upScales[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; } p;

shared float s_in0[1056];
shared float s_in1[1056];
shared float s_warp0[8];
shared float s_warp1[8];

uint smemIdx(uint i) {
    return i + (i >> 5u);
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint cols = p.cols;
    float sq0 = 0.0;
    float sq1 = 0.0;
    for (uint i = tid; i < cols; i += 256u) {
        float v0 = inputX[i];
        float v1 = inputX[cols + i];
        sq0 += v0 * v0;
        sq1 += v1 * v1;
    }
    float w0 = subgroupAdd(sq0);
    float w1 = subgroupAdd(sq1);
    if (subgroupElect()) {
        s_warp0[gl_SubgroupID] = w0;
        s_warp1[gl_SubgroupID] = w1;
    }
    barrier();
    float tot0 = 0.0;
    float tot1 = 0.0;
    for (uint w = 0u; w < 8u; ++w) {
        tot0 += s_warp0[w];
        tot1 += s_warp1[w];
    }
    float sc0 = inversesqrt(tot0 / float(cols) + 1e-6);
    float sc1 = inversesqrt(tot1 / float(cols) + 1e-6);
    for (uint i = tid; i < cols; i += 256u) {
        float nw = normWeight[i];
        uint si = smemIdx(i);
        s_in0[si] = inputX[i] * sc0 * nw;
        s_in1[si] = inputX[cols + i] * sc1 * nw;
    }
    barrier();

    const uint row = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    if (row >= p.rows) return;
    const uint elemsPerVec = uint(MOSS_GEMV_PACK) * 4u;
    const uint vecs = cols / elemsPerVec;
    const uint off = row * vecs;
    // vec4 = (gate_tok0, up_tok0, gate_tok1, up_tok1)
    vec4 s0 = vec4(0.0);
    vec4 s1 = vec4(0.0);
    for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
        uvec4 g = gateVec[off + v];
        uvec4 u = upVec[off + v];
        uint idx = smemIdx(v * elemsPerVec);
#if MOSS_GEMV_PACK == 2
        vec2 ga = unpackHalf2x16(g.x); vec2 ua = unpackHalf2x16(u.x);
        s0 = fma(vec4(ga.x, ua.x, ga.x, ua.x), vec4(s_in0[idx + 0u], s_in0[idx + 0u], s_in1[idx + 0u], s_in1[idx + 0u]), s0);
        s1 = fma(vec4(ga.y, ua.y, ga.y, ua.y), vec4(s_in0[idx + 1u], s_in0[idx + 1u], s_in1[idx + 1u], s_in1[idx + 1u]), s1);
        ga = unpackHalf2x16(g.y); ua = unpackHalf2x16(u.y);
        s0 = fma(vec4(ga.x, ua.x, ga.x, ua.x), vec4(s_in0[idx + 2u], s_in0[idx + 2u], s_in1[idx + 2u], s_in1[idx + 2u]), s0);
        s1 = fma(vec4(ga.y, ua.y, ga.y, ua.y), vec4(s_in0[idx + 3u], s_in0[idx + 3u], s_in1[idx + 3u], s_in1[idx + 3u]), s1);
        ga = unpackHalf2x16(g.z); ua = unpackHalf2x16(u.z);
        s0 = fma(vec4(ga.x, ua.x, ga.x, ua.x), vec4(s_in0[idx + 4u], s_in0[idx + 4u], s_in1[idx + 4u], s_in1[idx + 4u]), s0);
        s1 = fma(vec4(ga.y, ua.y, ga.y, ua.y), vec4(s_in0[idx + 5u], s_in0[idx + 5u], s_in1[idx + 5u], s_in1[idx + 5u]), s1);
        ga = unpackHalf2x16(g.w); ua = unpackHalf2x16(u.w);
        s0 = fma(vec4(ga.x, ua.x, ga.x, ua.x), vec4(s_in0[idx + 6u], s_in0[idx + 6u], s_in1[idx + 6u], s_in1[idx + 6u]), s0);
        s1 = fma(vec4(ga.y, ua.y, ga.y, ua.y), vec4(s_in0[idx + 7u], s_in0[idx + 7u], s_in1[idx + 7u], s_in1[idx + 7u]), s1);
#else
        uint gWords[4] = uint[4](g.x, g.y, g.z, g.w);
        uint uWords[4] = uint[4](u.x, u.y, u.z, u.w);
        for (uint k = 0u; k < 4u; ++k) {
            ivec2 w = ivec2(gWords[k], uWords[k]);
            uint base = idx + k * 4u;
            vec2 f0 = vec2(bitfieldExtract(w, 0, 8));
            vec2 f1 = vec2(bitfieldExtract(w, 8, 8));
            vec2 f2 = vec2(bitfieldExtract(w, 16, 8));
            vec2 f3 = vec2(bitfieldExtract(w, 24, 8));
            s0 = fma(vec4(f0, f0), vec4(s_in0[base + 0u], s_in0[base + 0u], s_in1[base + 0u], s_in1[base + 0u]), s0);
            s1 = fma(vec4(f1, f1), vec4(s_in0[base + 1u], s_in0[base + 1u], s_in1[base + 1u], s_in1[base + 1u]), s1);
            s0 = fma(vec4(f2, f2), vec4(s_in0[base + 2u], s_in0[base + 2u], s_in1[base + 2u], s_in1[base + 2u]), s0);
            s1 = fma(vec4(f3, f3), vec4(s_in0[base + 3u], s_in0[base + 3u], s_in1[base + 3u], s_in1[base + 3u]), s1);
        }
#endif
    }
    vec4 total = subgroupAdd(s0 + s1);
    if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
        float gs = gateScales[row];
        float us = upScales[row];
        total *= vec4(gs, us, gs, us);
#endif
        outputValue[row] = (total.x / (1.0 + exp(-total.x))) * total.y;
        outputValue[p.rows + row] = (total.z / (1.0 + exp(-total.z))) * total.w;
    }
}
