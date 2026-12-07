layout(local_size_x = 8, local_size_y = 8) in;

#ifdef MOSS_MATMUL_I8
layout(set = 0, binding = 0, std430) readonly buffer Weight { uint weights[]; };
#else
layout(set = 0, binding = 0, std430) readonly buffer Weight { uvec2 weights[]; };
#endif
layout(set = 0, binding = 1, std430) readonly buffer Input { vec4 inputs[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { vec4 outputs[]; };
#ifdef MOSS_MATMUL_I8
layout(set = 0, binding = 3, std430) readonly buffer Scale { vec4 scales[]; };
#endif
layout(push_constant) uniform Parameters { uint rows; uint cols; uint format; uint batch; } p;

const uint tile = 32u;
const uint inner = 32u;
const uint vectorSize = tile / 8u;
const uint packedInner = inner / 4u;
shared float matrixTile[32][33];
shared float inputTile[32][33];

void main() {
    uint rowBase = gl_WorkGroupID.x * tile;
    uint sampleBase = gl_WorkGroupID.y * tile;
    uint firstColumn = gl_LocalInvocationID.x * vectorSize;
    uint firstSample = gl_LocalInvocationID.y;
    vec4 sums[vectorSize];
    [[unroll]] for (uint s = 0u; s < vectorSize; ++s) {
        sums[s] = vec4(0.0);
    }
    for (uint start = 0u; start < p.cols; start += inner) {
        [[unroll]] for (uint offset = gl_LocalInvocationIndex; offset < tile * packedInner; offset += 64u) {
            uint item = offset / packedInner;
            uint packed = offset % packedInner;
            uint k = packed * 4u;
            uint weightIndex = ((rowBase + item) * p.cols + start) / 4u + packed;
#ifdef MOSS_MATMUL_I8
            int raw = int(weights[weightIndex]);
            matrixTile[k][item] = float(bitfieldExtract(raw, 0, 8));
            matrixTile[k + 1u][item] = float(bitfieldExtract(raw, 8, 8));
            matrixTile[k + 2u][item] = float(bitfieldExtract(raw, 16, 8));
            matrixTile[k + 3u][item] = float(bitfieldExtract(raw, 24, 8));
#else
            uvec2 raw = weights[weightIndex];
            vec2 a = unpackHalf2x16(raw.x);
            vec2 b = unpackHalf2x16(raw.y);
            matrixTile[k][item] = a.x;
            matrixTile[k + 1u][item] = a.y;
            matrixTile[k + 2u][item] = b.x;
            matrixTile[k + 3u][item] = b.y;
#endif
            uint sampleIndex = sampleBase + item;
            vec4 x = sampleIndex < p.batch ? inputs[(sampleIndex * p.cols + start) / 4u + packed] : vec4(0.0);
            inputTile[k][item] = x.x;
            inputTile[k + 1u][item] = x.y;
            inputTile[k + 2u][item] = x.z;
            inputTile[k + 3u][item] = x.w;
        }
        barrier();
        // Iterate each dot product in the same increasing K order as matmul.comp.
        [[unroll]] for (uint k = 0u; k < inner; ++k) {
            vec4 w = vec4(matrixTile[k][firstColumn], matrixTile[k][firstColumn + 1u],
                          matrixTile[k][firstColumn + 2u], matrixTile[k][firstColumn + 3u]);
            [[unroll]] for (uint s = 0u; s < vectorSize; ++s) {
                sums[s] = fma(vec4(inputTile[k][firstSample + s * 8u]), w, sums[s]);
            }
        }
        barrier();
    }
    [[unroll]] for (uint s = 0u; s < vectorSize; ++s) {
        uint sampleIndex = sampleBase + firstSample + s * 8u;
        if (sampleIndex < p.batch) {
#ifdef MOSS_MATMUL_I8
            outputs[(sampleIndex * p.rows + rowBase + firstColumn) / vectorSize] =
                sums[s] * scales[(rowBase + firstColumn) / vectorSize];
#else
            outputs[(sampleIndex * p.rows + rowBase + firstColumn) / vectorSize] = sums[s];
#endif
        }
    }
}
