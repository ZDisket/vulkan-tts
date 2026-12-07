layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) buffer Query { float q[]; };
layout(set = 0, binding = 1, std430) readonly buffer Key { float k[]; };
layout(set = 0, binding = 2, std430) readonly buffer Value { float v[]; };
layout(set = 0, binding = 3, std430) readonly buffer QueryNorm { float qWeight[]; };
layout(set = 0, binding = 4, std430) readonly buffer KeyNorm { float kWeight[]; };
layout(set = 0, binding = 5, std430) writeonly buffer KeyCache { uint keys[]; };
layout(set = 0, binding = 6, std430) writeonly buffer ValueCache { uint values[]; };
layout(set = 0, binding = 7, std430) readonly buffer RoPE { float rotations[]; };
layout(push_constant) uniform Params { uint start; uint rope; } p;
#include "tts_frame_position.glsl"

shared float partial[128];
shared float normalized[128];

const uint queryHeads = 16u;
const uint keyHeads = 8u;
const uint headSize = 128u;
const uint halfHead = headSize / 2u;

#include "tts_rope.glsl"

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint token = gl_WorkGroupID.y;
    uint group = gl_WorkGroupID.x;
    uint position = FRAME_START + token;
    bool query = group < queryHeads;
    uint head = query ? group : group - queryHeads;
    uint base = (token * (query ? queryHeads : keyHeads) + head) * headSize;

    float x = fp16(query ? q[base + lane] : k[base + lane]);
    float sum = 0.0;
    sum += x * x;
    partial[lane] = sum;
    barrier();
    for (uint stride = headSize / 2u; stride > 0u; stride >>= 1u) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        barrier();
    }
    float mean = partial[0] / float(headSize);
    float scale = inversesqrt(mean + 1e-6);
    float w = query ? qWeight[lane] : kWeight[lane];
    float normed = fp16(fp16(x * scale) * w);

    if (query && p.rope == 0u) {
        q[base + lane] = normed;
        return;
    }
    normalized[lane] = normed;
    barrier();
    if (query) {
        if (lane < halfHead) {
            vec2 pair = rotatePair(normalized[lane], normalized[lane + halfHead], position, lane);
            q[base + lane] = pair.x;
            q[base + lane + halfHead] = pair.y;
        }
    } else if (lane < halfHead / 2u) {
        uint col = lane * 2u;
        uint dest = (position * keyHeads + head) * halfHead + lane;
        vec2 a = vec2(normalized[col], normalized[col + halfHead]);
        vec2 b = vec2(normalized[col + 1u], normalized[col + halfHead + 1u]);
        if (p.rope != 0u) {
            a = rotatePair(a.x, a.y, position, col);
            b = rotatePair(b.x, b.y, position, col + 1u);
        }
        keys[dest] = packHalf2x16(vec2(a.x, b.x));
        keys[dest + halfHead / 2u] = packHalf2x16(vec2(a.y, b.y));
        values[dest] = packHalf2x16(vec2(v[base + col], v[base + col + 1u]));
        values[dest + halfHead / 2u] = packHalf2x16(vec2(v[base + col + halfHead], v[base + col + halfHead + 1u]));
    }
}
