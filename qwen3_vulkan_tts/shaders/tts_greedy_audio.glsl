#include "codec_half.glsl"
#include "greedy_compare.glsl"

layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) readonly buffer Logits { float logits[]; };
layout(set = 0, binding = 1, std430) writeonly buffer Tokens { uint tokens[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Feedback { float feedback[]; };
layout(set = 0, binding = 3, std430) readonly buffer Embedding { uint embedding[]; };
layout(set = 0, binding = 4, std430) readonly buffer Scales { float scales[]; };
layout(push_constant) uniform Parameters { uint slot; uint width; uint format; } p;

shared float scores[128];
shared uint ids[128];

void main() {
    uint lane = gl_LocalInvocationID.x;
    float score = uintBitsToFloat(0xff800000u);
    uint id = 0xffffffffu;
    // The 1025th logit is the padding code.
    for (uint i = lane; i < 1024u; i += 128u) {
        float value = halfRound(logits[i]);
        if (greedyBetter(value, i, score, id)) {
            score = value;
            id = i;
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

    uint token = ids[0];
    if (lane == 0u) tokens[p.slot] = token;
#ifdef MOSS_FINITE_WINNER
    // The host reports an empty distribution. Keep the feedback read in bounds.
    if (token == 0xffffffffu) return;
#endif
    if (p.width == 0u) return;

#include "tts_audio_feedback.glsl"
}
