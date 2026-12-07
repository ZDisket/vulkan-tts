layout(local_size_x = 256u) in;

layout(set = 0, binding = 0, std430) readonly buffer InputX { float inputX[]; };
layout(set = 0, binding = 1, std430) readonly buffer AdalnNormW { float adalnNormW[]; };
layout(set = 0, binding = 2, std430) readonly buffer AdalnCoeffs { float coeffs[]; };
layout(set = 0, binding = 3, std430) readonly buffer InputNormW { float inputNormW[]; };
layout(set = 0, binding = 4, std430) readonly buffer QWeight { uvec4 qW[]; };
layout(set = 0, binding = 5, std430) readonly buffer KWeight { uvec4 kW[]; };
layout(set = 0, binding = 6, std430) readonly buffer VWeight { uvec4 vW[]; };
layout(set = 0, binding = 7, std430) writeonly buffer OutX { float outX[]; };
layout(set = 0, binding = 8, std430) writeonly buffer OutQ { float outQ[]; };
layout(set = 0, binding = 9, std430) writeonly buffer OutK { float outK[]; };
layout(set = 0, binding = 10, std430) writeonly buffer OutV { float outV[]; };
#if MOSS_GEMV_PACK == 4
layout(set = 0, binding = 11, std430) readonly buffer QScale { float qScale[]; };
layout(set = 0, binding = 12, std430) readonly buffer KScale { float kScale[]; };
layout(set = 0, binding = 13, std430) readonly buffer VScale { float vScale[]; };
#endif
layout(push_constant) uniform Parameters { uint qRows; uint kRows; uint vRows; uint cols; } p;

shared float s_in[2112];
shared float s_warp[8];

float fp16(float value) {
    return unpackHalf2x16(packHalf2x16(vec2(value, 0.0))).x;
}

uint smemIdx(uint i) {
    return i + (i >> 5u);
}

void accumulateFromShared(inout float sum0, inout float sum1, uvec4 packed, uint colBase) {
#if MOSS_GEMV_PACK == 2
    uint idx = smemIdx(colBase);
    vec2 w0 = unpackHalf2x16(packed.x);
    vec2 w1 = unpackHalf2x16(packed.y);
    vec2 w2 = unpackHalf2x16(packed.z);
    vec2 w3 = unpackHalf2x16(packed.w);
    sum0 = fma(w0.x, s_in[idx + 0u], sum0);
    sum1 = fma(w0.y, s_in[idx + 1u], sum1);
    sum0 = fma(w1.x, s_in[idx + 2u], sum0);
    sum1 = fma(w1.y, s_in[idx + 3u], sum1);
    sum0 = fma(w2.x, s_in[idx + 4u], sum0);
    sum1 = fma(w2.y, s_in[idx + 5u], sum1);
    sum0 = fma(w3.x, s_in[idx + 6u], sum0);
    sum1 = fma(w3.y, s_in[idx + 7u], sum1);
#else
    uint idx = smemIdx(colBase);
    int p0 = int(packed.x);
    int p1 = int(packed.y);
    int p2 = int(packed.z);
    int p3 = int(packed.w);
    sum0 = fma(float(bitfieldExtract(p0, 0, 8)), s_in[idx + 0u], sum0);
    sum1 = fma(float(bitfieldExtract(p0, 8, 8)), s_in[idx + 1u], sum1);
    sum0 = fma(float(bitfieldExtract(p0, 16, 8)), s_in[idx + 2u], sum0);
    sum1 = fma(float(bitfieldExtract(p0, 24, 8)), s_in[idx + 3u], sum1);
    sum0 = fma(float(bitfieldExtract(p1, 0, 8)), s_in[idx + 4u], sum0);
    sum1 = fma(float(bitfieldExtract(p1, 8, 8)), s_in[idx + 5u], sum1);
    sum0 = fma(float(bitfieldExtract(p1, 16, 8)), s_in[idx + 6u], sum0);
    sum1 = fma(float(bitfieldExtract(p1, 24, 8)), s_in[idx + 7u], sum1);
    sum0 = fma(float(bitfieldExtract(p2, 0, 8)), s_in[idx + 8u], sum0);
    sum1 = fma(float(bitfieldExtract(p2, 8, 8)), s_in[idx + 9u], sum1);
    sum0 = fma(float(bitfieldExtract(p2, 16, 8)), s_in[idx + 10u], sum0);
    sum1 = fma(float(bitfieldExtract(p2, 24, 8)), s_in[idx + 11u], sum1);
    sum0 = fma(float(bitfieldExtract(p3, 0, 8)), s_in[idx + 12u], sum0);
    sum1 = fma(float(bitfieldExtract(p3, 8, 8)), s_in[idx + 13u], sum1);
    sum0 = fma(float(bitfieldExtract(p3, 16, 8)), s_in[idx + 14u], sum0);
    sum1 = fma(float(bitfieldExtract(p3, 24, 8)), s_in[idx + 15u], sum1);
#endif
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint cols = p.cols;
    // Stage 1: AdaLN (halfVariance = true)
    float sum1 = 0.0;
    for (uint i = tid; i < cols; i += 256u) {
        float v = inputX[i];
        sum1 += fp16(v * v);
    }
    float ws1 = subgroupAdd(sum1);
    if (subgroupElect()) s_warp[gl_SubgroupID] = ws1;
    barrier();
    float tot1 = 0.0;
    for (uint w = 0u; w < 8u; ++w) tot1 += s_warp[w];
    float scale1 = fp16(inversesqrt(fp16(fp16(tot1 / float(cols)) + 1e-6)));

    // Stage 2: Apply AdaLN condition, write outX from WG 0, and compute input_norm variance
    float sum2 = 0.0;
    const bool writeOut = gl_WorkGroupID.x == 0u;
    for (uint i = tid; i < cols; i += 256u) {
        float v = inputX[i];
        float normed = fp16(fp16(v * scale1) * adalnNormW[i]);
        float adapt = fp16(fp16(normed * coeffs[i]) + coeffs[cols + i]);
        float xNew = fp16(v + adapt);
        if (writeOut) outX[i] = xNew;
        s_in[smemIdx(i)] = xNew;
        sum2 += xNew * xNew;
    }
    float ws2 = subgroupAdd(sum2);
    if (subgroupElect()) s_warp[gl_SubgroupID] = ws2;
    barrier();
    float tot2 = 0.0;
    for (uint w = 0u; w < 8u; ++w) tot2 += s_warp[w];
    float scale2 = inversesqrt(tot2 / float(cols) + 1e-6);
    for (uint i = tid; i < cols; i += 256u) {
        uint si = smemIdx(i);
        s_in[si] = fp16(fp16(s_in[si] * scale2) * inputNormW[i]);
    }
    barrier();

    // Stage 3: QKV GEMV from shared memory
    const uint row = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    const uint totalRows = p.qRows + p.kRows + p.vRows;
    if (row >= totalRows) return;
    const uint elemsPerVec = uint(MOSS_GEMV_PACK) * 4u;
    const uint vecs = cols / elemsPerVec;
    float sum0 = 0.0;
    float s1 = 0.0;
    if (row < p.qRows) {
        const uint off = row * vecs;
        for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
            accumulateFromShared(sum0, s1, qW[off + v], v * elemsPerVec);
        }
        float sum = subgroupAdd(sum0 + s1);
        if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
            sum *= qScale[row];
#endif
            outQ[row] = sum;
        }
    } else if (row < p.qRows + p.kRows) {
        const uint kRow = row - p.qRows;
        const uint off = kRow * vecs;
        for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
            accumulateFromShared(sum0, s1, kW[off + v], v * elemsPerVec);
        }
        float sum = subgroupAdd(sum0 + s1);
        if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
            sum *= kScale[kRow];
#endif
            outK[kRow] = sum;
        }
    } else {
        const uint vRow = row - p.qRows - p.kRows;
        const uint off = vRow * vecs;
        for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
            accumulateFromShared(sum0, s1, vW[off + v], v * elemsPerVec);
        }
        float sum = subgroupAdd(sum0 + s1);
        if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
            sum *= vScale[vRow];
#endif
            outV[vRow] = sum;
        }
    }
}
