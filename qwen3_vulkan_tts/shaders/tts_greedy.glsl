#include "codec_half.glsl"
#include "greedy_compare.glsl"

layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) readonly buffer Logits { float logits[]; };
layout(set = 0, binding = 1, std430) writeonly buffer Winners { uvec2 winners[]; };
layout(push_constant) uniform Shape { uint count; uint first_row; uint first_group; } p;
shared float scores[128];
shared uint ids[128];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint group = gl_WorkGroupID.x;
    if (p.count == 0u || group > (p.count - 1u) / 1024u) return;
    uint start = 1024u * group;
    uint count = min(1024u, p.count - start);
    float score = uintBitsToFloat(0xff800000u);
    uint id = 0xffffffffu;
    for (uint offset = lane; offset < count; offset += 128u) {
        uint i = start + offset;
        float value = halfRound(logits[i]);
        uint global_id = p.first_row + i;
        if (greedyBetter(value, global_id, score, id)) {
            score = value;
            id = global_id;
        }
    }
    scores[lane] = score;
    ids[lane] = id;
    barrier();
    for (uint stride = 64u; stride != 0u; stride >>= 1u) {
        if (lane < stride && greedyBetter(scores[lane + stride], ids[lane + stride], scores[lane], ids[lane])) {
            scores[lane] = scores[lane + stride];
            ids[lane] = ids[lane + stride];
        }
        barrier();
    }
    if (lane == 0u) winners[p.first_group + group] = uvec2(floatBitsToUint(scores[0]), ids[0]);
}
