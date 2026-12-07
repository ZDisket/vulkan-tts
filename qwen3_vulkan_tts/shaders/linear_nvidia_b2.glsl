layout(local_size_x = 128u) in;

// Fused Batch=2 Linear + Residual Add: reads each weight uvec4 ONCE for both token 0 and token 1!
layout(set = 0, binding = 0, std430) readonly buffer Weight { uvec4 weightVec[]; };
layout(set = 0, binding = 1, std430) readonly buffer Input { vec4 inputVec[]; };
layout(set = 0, binding = 2, std430) buffer Output { float outputValue[]; };
layout(set = 0, binding = 3, std430) readonly buffer Scale { float scale[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; uint format; uint batch; } p;

void main() {
    const uint row = gl_WorkGroupID.x * 4u + gl_SubgroupID;
    if (row >= p.rows) return;
    const uint vecs = p.cols / (MOSS_GEMV_PACK * 4u);
    const uint off = row * vecs;
    const uint tok1VecOff = p.cols >> 2u;  // cols / 4 vec4s
    vec2 s0 = vec2(0.0);
    vec2 s1 = vec2(0.0);
    for (uint v = gl_SubgroupInvocationID; v < vecs; v += 32u) {
        uvec4 packed = weightVec[off + v];
#if MOSS_GEMV_PACK == 2
        uint xBase = v * 2u;
        vec4 a0 = inputVec[xBase];
        vec4 a1 = inputVec[xBase + 1u];
        vec4 b0 = inputVec[tok1VecOff + xBase];
        vec4 b1 = inputVec[tok1VecOff + xBase + 1u];
        vec2 w0 = unpackHalf2x16(packed.x);
        vec2 w1 = unpackHalf2x16(packed.y);
        vec2 w2 = unpackHalf2x16(packed.z);
        vec2 w3 = unpackHalf2x16(packed.w);
        s0 = fma(vec2(w0.x), vec2(a0.x, b0.x), s0);
        s1 = fma(vec2(w0.y), vec2(a0.y, b0.y), s1);
        s0 = fma(vec2(w1.x), vec2(a0.z, b0.z), s0);
        s1 = fma(vec2(w1.y), vec2(a0.w, b0.w), s1);
        s0 = fma(vec2(w2.x), vec2(a1.x, b1.x), s0);
        s1 = fma(vec2(w2.y), vec2(a1.y, b1.y), s1);
        s0 = fma(vec2(w3.x), vec2(a1.z, b1.z), s0);
        s1 = fma(vec2(w3.y), vec2(a1.w, b1.w), s1);
#else
        uint xBase = v * 4u;
        vec4 a0 = inputVec[xBase];
        vec4 a1 = inputVec[xBase + 1u];
        vec4 a2 = inputVec[xBase + 2u];
        vec4 a3 = inputVec[xBase + 3u];
        vec4 b0 = inputVec[tok1VecOff + xBase];
        vec4 b1 = inputVec[tok1VecOff + xBase + 1u];
        vec4 b2 = inputVec[tok1VecOff + xBase + 2u];
        vec4 b3 = inputVec[tok1VecOff + xBase + 3u];
        int p0 = int(packed.x);
        int p1 = int(packed.y);
        int p2 = int(packed.z);
        int p3 = int(packed.w);
        s0 = fma(vec2(float(bitfieldExtract(p0, 0, 8))), vec2(a0.x, b0.x), s0);
        s1 = fma(vec2(float(bitfieldExtract(p0, 8, 8))), vec2(a0.y, b0.y), s1);
        s0 = fma(vec2(float(bitfieldExtract(p0, 16, 8))), vec2(a0.z, b0.z), s0);
        s1 = fma(vec2(float(bitfieldExtract(p0, 24, 8))), vec2(a0.w, b0.w), s1);
        s0 = fma(vec2(float(bitfieldExtract(p1, 0, 8))), vec2(a1.x, b1.x), s0);
        s1 = fma(vec2(float(bitfieldExtract(p1, 8, 8))), vec2(a1.y, b1.y), s1);
        s0 = fma(vec2(float(bitfieldExtract(p1, 16, 8))), vec2(a1.z, b1.z), s0);
        s1 = fma(vec2(float(bitfieldExtract(p1, 24, 8))), vec2(a1.w, b1.w), s1);
        s0 = fma(vec2(float(bitfieldExtract(p2, 0, 8))), vec2(a2.x, b2.x), s0);
        s1 = fma(vec2(float(bitfieldExtract(p2, 8, 8))), vec2(a2.y, b2.y), s1);
        s0 = fma(vec2(float(bitfieldExtract(p2, 16, 8))), vec2(a2.z, b2.z), s0);
        s1 = fma(vec2(float(bitfieldExtract(p2, 24, 8))), vec2(a2.w, b2.w), s1);
        s0 = fma(vec2(float(bitfieldExtract(p3, 0, 8))), vec2(a3.x, b3.x), s0);
        s1 = fma(vec2(float(bitfieldExtract(p3, 8, 8))), vec2(a3.y, b3.y), s1);
        s0 = fma(vec2(float(bitfieldExtract(p3, 16, 8))), vec2(a3.z, b3.z), s0);
        s1 = fma(vec2(float(bitfieldExtract(p3, 24, 8))), vec2(a3.w, b3.w), s1);
#endif
    }
    vec2 sum = subgroupAdd(s0 + s1);
    if (subgroupElect()) {
#if MOSS_GEMV_PACK == 4
        sum *= scale[row];
#endif
        outputValue[row] = outputValue[row] + sum.x;
        outputValue[p.rows + row] = outputValue[p.rows + row] + sum.y;
    }
}
