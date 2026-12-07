layout(local_size_x = 128u) in;

layout(set = 0, binding = 0, std430) readonly buffer Weight { uvec4 weightVec[]; };
layout(set = 0, binding = 1, std430) readonly buffer Input { vec4 inputVec[]; };
#ifdef MOSS_GEMV_RESIDUAL
layout(set = 0, binding = 2, std430) buffer Output { float outputValue[]; };
#else
layout(set = 0, binding = 2, std430) writeonly buffer Output { float outputValue[]; };
#endif
layout(set = 0, binding = 3, std430) readonly buffer Scale { float scale[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; uint format; uint batch; } p;

shared float warpSums[4];

void main() {
    const uint row = gl_WorkGroupID.x;
    if (row >= p.rows) return;
    const uint vecs = p.cols / (MOSS_GEMV_PACK * 4u);
    const uint off = row * vecs;
    float sum0 = 0.0;
    float sum1 = 0.0;
    for (uint v = gl_LocalInvocationID.x; v < vecs; v += 128u) {
        uvec4 packed = weightVec[off + v];
#if MOSS_GEMV_PACK == 2
        uint xBase = v * 2u;
        vec4 x0 = inputVec[xBase];
        vec4 x1 = inputVec[xBase + 1u];
        vec2 w0 = unpackHalf2x16(packed.x);
        vec2 w1 = unpackHalf2x16(packed.y);
        vec2 w2 = unpackHalf2x16(packed.z);
        vec2 w3 = unpackHalf2x16(packed.w);
        sum0 = fma(w0.x, x0.x, sum0);
        sum1 = fma(w0.y, x0.y, sum1);
        sum0 = fma(w1.x, x0.z, sum0);
        sum1 = fma(w1.y, x0.w, sum1);
        sum0 = fma(w2.x, x1.x, sum0);
        sum1 = fma(w2.y, x1.y, sum1);
        sum0 = fma(w3.x, x1.z, sum0);
        sum1 = fma(w3.y, x1.w, sum1);
#else
        uint xBase = v * 4u;
        vec4 x0 = inputVec[xBase];
        vec4 x1 = inputVec[xBase + 1u];
        vec4 x2 = inputVec[xBase + 2u];
        vec4 x3 = inputVec[xBase + 3u];
        int p0 = int(packed.x);
        int p1 = int(packed.y);
        int p2 = int(packed.z);
        int p3 = int(packed.w);
        sum0 = fma(float(bitfieldExtract(p0, 0, 8)), x0.x, sum0);
        sum1 = fma(float(bitfieldExtract(p0, 8, 8)), x0.y, sum1);
        sum0 = fma(float(bitfieldExtract(p0, 16, 8)), x0.z, sum0);
        sum1 = fma(float(bitfieldExtract(p0, 24, 8)), x0.w, sum1);
        sum0 = fma(float(bitfieldExtract(p1, 0, 8)), x1.x, sum0);
        sum1 = fma(float(bitfieldExtract(p1, 8, 8)), x1.y, sum1);
        sum0 = fma(float(bitfieldExtract(p1, 16, 8)), x1.z, sum0);
        sum1 = fma(float(bitfieldExtract(p1, 24, 8)), x1.w, sum1);
        sum0 = fma(float(bitfieldExtract(p2, 0, 8)), x2.x, sum0);
        sum1 = fma(float(bitfieldExtract(p2, 8, 8)), x2.y, sum1);
        sum0 = fma(float(bitfieldExtract(p2, 16, 8)), x2.z, sum0);
        sum1 = fma(float(bitfieldExtract(p2, 24, 8)), x2.w, sum1);
        sum0 = fma(float(bitfieldExtract(p3, 0, 8)), x3.x, sum0);
        sum1 = fma(float(bitfieldExtract(p3, 8, 8)), x3.y, sum1);
        sum0 = fma(float(bitfieldExtract(p3, 16, 8)), x3.z, sum0);
        sum1 = fma(float(bitfieldExtract(p3, 24, 8)), x3.w, sum1);
#endif
    }
    float ws = subgroupAdd(sum0 + sum1);
    if (subgroupElect()) warpSums[gl_SubgroupID] = ws;
    barrier();
    if (gl_LocalInvocationID.x == 0u) {
        float sum = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3]);
#if MOSS_GEMV_PACK == 4
        sum *= scale[row];
#endif
#ifdef MOSS_GEMV_RESIDUAL
        const float rounded = unpackHalf2x16(packHalf2x16(vec2(sum, 0.0))).x;
        outputValue[row] = unpackHalf2x16(packHalf2x16(vec2(outputValue[row] + rounded, 0.0))).x;
#elif defined(MOSS_GEMV_ROUND)
        outputValue[row] = unpackHalf2x16(packHalf2x16(vec2(sum, 0.0))).x;
#else
        outputValue[row] = sum;
#endif
    }
}
