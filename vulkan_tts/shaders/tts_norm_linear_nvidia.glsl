layout(local_size_x = 128u) in;

layout(set = 0, binding = 0, std430) readonly buffer Weight { uvec4 weightVec[]; };
layout(set = 0, binding = 1, std430) readonly buffer InputX { float inputX[]; };
layout(set = 0, binding = 2, std430) readonly buffer NormW { float normWeight[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float outputValue[]; };
layout(set = 0, binding = 4, std430) readonly buffer Scale { float scale[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; uint roundInput; uint halfVariance; } p;

#include "tts_norm_shared.glsl"

void main() {
    computeNormToShared(p.cols, p.roundInput != 0u, p.halfVariance != 0u);
    const uint row = gl_WorkGroupID.x;
    if (row >= p.rows) return;
    const uint elemsPerVec = uint(MOSS_GEMV_PACK) * 4u;
    const uint vecs = p.cols / elemsPerVec;
    const uint off = row * vecs;
    float sum0 = 0.0;
    float sum1 = 0.0;
    for (uint v = gl_LocalInvocationID.x; v < vecs; v += 128u) {
        uvec4 packed = weightVec[off + v];
        uint idx = smemIdx(v * elemsPerVec);
#if MOSS_GEMV_PACK == 2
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
    float ws = subgroupAdd(sum0 + sum1);
    if (subgroupElect()) s_warp[gl_SubgroupID] = ws;
    barrier();
    if (gl_LocalInvocationID.x == 0u) {
        float sum = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
#if MOSS_GEMV_PACK == 4
        sum *= scale[row];
#endif
        outputValue[row] = sum;
    }
}
