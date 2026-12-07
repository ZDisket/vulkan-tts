layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) readonly buffer Query { float q[]; };
layout(set = 0, binding = 1, std430) readonly buffer KeyCache { uint keys[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Scores { float scores[]; };
#ifdef MOSS_RECORDED_POSITION
layout(set = 0, binding = 3, std430) readonly buffer Position { uint frameWords[]; };
#define VISIBLE_KEYS (frameWords[2048] + 1u)
#else
layout(push_constant) uniform Params { uint visible; } p;
#define VISIBLE_KEYS p.visible
#endif

shared float query[128];
shared float partial[128];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint head = gl_WorkGroupID.x;
    uint base = gl_WorkGroupID.y * 16u;
    uint key = base + lane / 8u;
    uint dotLane = lane % 8u;
    uint keyHead = (head / 2u) * 64u;

    query[lane] = q[head * 128u + lane];
    barrier();
    float contribution = 0.0;
    if (key < VISIBLE_KEYS) {
        // One key still accumulates eight ordered FMA chains, as in the
        // portable attention shader, before the ascending scalar reduction.
        for (uint pair = dotLane; pair < 64u; pair += 8u) {
            vec2 k = unpackHalf2x16(keys[key * 512u + keyHead + pair]);
            contribution = fma(query[pair * 2u], k.x, contribution);
            contribution = fma(query[pair * 2u + 1u], k.y, contribution);
        }
    }
    partial[lane] = contribution;
    barrier();
    if (dotLane == 0u && key < VISIBLE_KEYS) {
        float dotProduct = 0.0;
        for (uint j = 0; j < 8u; ++j) dotProduct += partial[lane + j];
        scores[head * VISIBLE_KEYS + key] = dotProduct * 0.0883883476;
    }
}
