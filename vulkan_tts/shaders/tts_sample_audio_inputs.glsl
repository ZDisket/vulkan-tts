#include "codec_half.glsl"

layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) readonly buffer Logits { float logits[]; };
layout(set = 0, binding = 1, std430) writeonly buffer Tokens { uint tokens[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Feedback { float feedback[]; };
layout(set = 0, binding = 3, std430) readonly buffer Embedding { uint embedding[]; };
layout(set = 0, binding = 4, std430) readonly buffer Scales { float scales[]; };
layout(set = 0, binding = 5, std430) writeonly buffer Archived { float archived[]; };
layout(set = 0, binding = 6, std430) readonly buffer SamplingInputs {
    uint topK;
    float temperature;
    float topP;
#if defined(REPETITION)
    float penalty;
    uvec2 draws[32];
    uint seen[1024];
#else
    uvec2 draws[];
#endif
} sampling;
layout(push_constant) uniform Parameters { uint slot; uint width; uint format; } p;

uint rankKey(float raw, uint id) {
    uint bits = packHalf2x16(vec2(raw, 0.0)) & 65535u;
    if ((bits & 0x7c00u) == 0x7c00u) return 0u;
    if ((bits & 0x7fffu) == 0u) bits = 0u;
    uint ordered = (bits & 0x8000u) != 0u ? 65535u ^ bits : 0x8000u | bits;
    return (ordered << 10u) | (1023u - id);
}
