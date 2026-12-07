layout(local_size_x = 256u) in;

// Fused Batch=2 RMSNorm + QKV projection: reads each Q/K/V weight ONCE for both token 0 and token 1!
layout(set = 0, binding = 0, std430) readonly buffer InputX { float inputX[]; };
layout(set = 0, binding = 1, std430) readonly buffer NormW { float normWeight[]; };
layout(set = 0, binding = 2, std430) readonly buffer QWeight { uvec4 qW[]; };
layout(set = 0, binding = 3, std430) readonly buffer KWeight { uvec4 kW[]; };
layout(set = 0, binding = 4, std430) readonly buffer VWeight { uvec4 vW[]; };
layout(set = 0, binding = 5, std430) writeonly buffer OutQ { float outQ[]; };
layout(set = 0, binding = 6, std430) writeonly buffer OutK { float outK[]; };
layout(set = 0, binding = 7, std430) writeonly buffer OutV { float outV[]; };
#if MOSS_GEMV_PACK == 4
layout(set = 0, binding = 8, std430) readonly buffer QScale { float qScale[]; };
layout(set = 0, binding = 9, std430) readonly buffer KScale { float kScale[]; };
layout(set = 0, binding = 10, std430) readonly buffer VScale { float vScale[]; };
#endif
layout(push_constant) uniform Parameters { uint qRows; uint kRows; uint vRows; uint cols; } p;

shared float s_in0[1056];
shared float s_in1[1056];
shared float s_warp0[8];
shared float s_warp1[8];

uint smemIdx(uint i) {
    return i + (i >> 5u);
}

void accumB2(inout vec2 s0, inout vec2 s1, uvec4 packed, uint colBase) {
    uint idx = smemIdx(colBase);
#if MOSS_GEMV_PACK == 2
    vec2 w0 = unpackHalf2x16(packed.x);
    vec2 w1 = unpackHalf2x16(packed.y);
    vec2 w2 = unpackHalf2x16(packed.z);
    vec2 w3 = unpackHalf2x16(packed.w);
    s0 = fma(vec2(w0.x), vec2(s_in0[idx + 0u], s_in1[idx + 0u]), s0);
    s1 = fma(vec2(w0.y), vec2(s_in0[idx + 1u], s_in1[idx + 1u]), s1);
    s0 = fma(vec2(w1.x), vec2(s_in0[idx + 2u], s_in1[idx + 2u]), s0);
    s1 = fma(vec2(w1.y), vec2(s_in0[idx + 3u], s_in1[idx + 3u]), s1);
    s0 = fma(vec2(w2.x), vec2(s_in0[idx + 4u], s_in1[idx + 4u]), s0);
    s1 = fma(vec2(w2.y), vec2(s_in0[idx + 5u], s_in1[idx + 5u]), s1);
    s0 = fma(vec2(w3.x), vec2(s_in0[idx + 6u], s_in1[idx + 6u]), s0);
    s1 = fma(vec2(w3.y), vec2(s_in0[idx + 7u], s_in1[idx + 7u]), s1);
#else
    int p0 = int(packed.x);
    int p1 = int(packed.y);
    int p2 = int(packed.z);
    int p3 = int(packed.w);
    s0 = fma(vec2(float(bitfieldExtract(p0, 0, 8))), vec2(s_in0[idx + 0u], s_in1[idx + 0u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p0, 8, 8))), vec2(s_in0[idx + 1u], s_in1[idx + 1u]), s1);
    s0 = fma(vec2(float(bitfieldExtract(p0, 16, 8))), vec2(s_in0[idx + 2u], s_in1[idx + 2u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p0, 24, 8))), vec2(s_in0[idx + 3u], s_in1[idx + 3u]), s1);
    s0 = fma(vec2(float(bitfieldExtract(p1, 0, 8))), vec2(s_in0[idx + 4u], s_in1[idx + 4u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p1, 8, 8))), vec2(s_in0[idx + 5u], s_in1[idx + 5u]), s1);
    s0 = fma(vec2(float(bitfieldExtract(p1, 16, 8))), vec2(s_in0[idx + 6u], s_in1[idx + 6u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p1, 24, 8))), vec2(s_in0[idx + 7u], s_in1[idx + 7u]), s1);
    s0 = fma(vec2(float(bitfieldExtract(p2, 0, 8))), vec2(s_in0[idx + 8u], s_in1[idx + 8u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p2, 8, 8))), vec2(s_in0[idx + 9u], s_in1[idx + 9u]), s1);
    s0 = fma(vec2(float(bitfieldExtract(p2, 16, 8))), vec2(s_in0[idx + 10u], s_in1[idx + 10u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p2, 24, 8))), vec2(s_in0[idx + 11u], s_in1[idx + 11u]), s1);
    s0 = fma(vec2(float(bitfieldExtract(p3, 0, 8))), vec2(s_in0[idx + 12u], s_in1[idx + 12u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p3, 8, 8))), vec2(s_in0[idx + 13u], s_in1[idx + 13u]), s1);
    s0 = fma(vec2(float(bitfieldExtract(p3, 16, 8))), vec2(s_in0[idx + 14u], s_in1[idx + 14u]), s0);
    s1 = fma(vec2(float(bitfieldExtract(p3, 24, 8))), vec2(s_in0[idx + 15u], s_in1[idx + 15u]), s1);
#endif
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
    const uint totalRows = p.qRows + p.kRows + p.vRows;
    if (row >= totalRows) return;
    const uint elemsPerVec = uint(MOSS_GEMV_PACK) * 4u;
    const uint vecs = cols / elemsPerVec;
    vec2 sum0 = vec2(0.0);
    vec2 sum1 = vec2(0.0);
    if (row < p.qRows) {
        const uint off = row * vecs;
        for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
            accumB2(sum0, sum1, qW[off + v], v * elemsPerVec);
        }
        vec2 tot = subgroupAdd(sum0 + sum1);
        if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
            tot *= qScale[row];
#endif
            outQ[row] = tot.x;
            outQ[p.qRows + row] = tot.y;
        }
    } else if (row < p.qRows + p.kRows) {
        const uint kRow = row - p.qRows;
        const uint off = kRow * vecs;
        for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
            accumB2(sum0, sum1, kW[off + v], v * elemsPerVec);
        }
        vec2 tot = subgroupAdd(sum0 + sum1);
        if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
            tot *= kScale[kRow];
#endif
            outK[kRow] = tot.x;
            outK[p.kRows + kRow] = tot.y;
        }
    } else {
        const uint vRow = row - p.qRows - p.kRows;
        const uint off = vRow * vecs;
        for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
            accumB2(sum0, sum1, vW[off + v], v * elemsPerVec);
        }
        vec2 tot = subgroupAdd(sum0 + sum1);
        if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
            tot *= vScale[vRow];
#endif
            outV[vRow] = tot.x;
            outV[p.vRows + vRow] = tot.y;
        }
    }
}
