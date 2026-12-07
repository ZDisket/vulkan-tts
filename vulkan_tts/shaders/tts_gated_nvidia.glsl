layout(local_size_x = 128u) in;

layout(set = 0, binding = 0, std430) readonly buffer GateWeight { uvec4 gateVec[]; };
layout(set = 0, binding = 1, std430) readonly buffer UpWeight { uvec4 upVec[]; };
layout(set = 0, binding = 2, std430) readonly buffer Input { vec4 inputVec[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { float outputValue[]; };
layout(set = 0, binding = 4, std430) readonly buffer GateScale { float gateScales[]; };
layout(set = 0, binding = 5, std430) readonly buffer UpScale { float upScales[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; } p;

float fp16(float value) {
    return unpackHalf2x16(packHalf2x16(vec2(value, 0.0))).x;
}

void main() {
    const uint lanes = 32u;
    const uint row = gl_WorkGroupID.x * 4u + gl_SubgroupID;
    if (row >= p.rows) return;
    const uint vecs = p.cols / (MOSS_GEMV_PACK * 4u);
    const uint off = row * vecs;
    vec2 s0 = vec2(0.0);
    vec2 s1 = vec2(0.0);
    for (uint v = gl_SubgroupInvocationID; v < vecs; v += lanes) {
        uvec4 g = gateVec[off + v];
        uvec4 u = upVec[off + v];
#if MOSS_GEMV_PACK == 2
        uint xBase = v * 2u;
        vec4 x0 = inputVec[xBase];
        vec4 x1 = inputVec[xBase + 1u];
        vec2 ga = unpackHalf2x16(g.x); vec2 ua = unpackHalf2x16(u.x);
        s0 = fma(vec2(ga.x, ua.x), vec2(x0.x), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(x0.y), s1);
        ga = unpackHalf2x16(g.y); ua = unpackHalf2x16(u.y);
        s0 = fma(vec2(ga.x, ua.x), vec2(x0.z), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(x0.w), s1);
        ga = unpackHalf2x16(g.z); ua = unpackHalf2x16(u.z);
        s0 = fma(vec2(ga.x, ua.x), vec2(x1.x), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(x1.y), s1);
        ga = unpackHalf2x16(g.w); ua = unpackHalf2x16(u.w);
        s0 = fma(vec2(ga.x, ua.x), vec2(x1.z), s0);
        s1 = fma(vec2(ga.y, ua.y), vec2(x1.w), s1);
#else
        uint xBase = v * 4u;
        vec4 x0 = inputVec[xBase];
        vec4 x1 = inputVec[xBase + 1u];
        vec4 x2 = inputVec[xBase + 2u];
        vec4 x3 = inputVec[xBase + 3u];
        ivec2 w = ivec2(g.x, u.x);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(x0.x), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(x0.y), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(x0.z), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(x0.w), s1);
        w = ivec2(g.y, u.y);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(x1.x), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(x1.y), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(x1.z), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(x1.w), s1);
        w = ivec2(g.z, u.z);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(x2.x), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(x2.y), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(x2.z), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(x2.w), s1);
        w = ivec2(g.w, u.w);
        s0 = fma(vec2(bitfieldExtract(w, 0, 8)), vec2(x3.x), s0);
        s1 = fma(vec2(bitfieldExtract(w, 8, 8)), vec2(x3.y), s1);
        s0 = fma(vec2(bitfieldExtract(w, 16, 8)), vec2(x3.z), s0);
        s1 = fma(vec2(bitfieldExtract(w, 24, 8)), vec2(x3.w), s1);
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
