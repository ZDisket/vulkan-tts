layout(local_size_x = MOSS_ROWS / 4, local_size_y = MOSS_BATCH / 4) in;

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

const uint rowTile = uint(MOSS_ROWS);
const uint sampleTile = uint(MOSS_BATCH);
const uint inner = uint(MOSS_INNER);
const uint packedInner = inner / 4u;
const uint lanes = uint(MOSS_ROWS * MOSS_BATCH / 16);
const uint sampleLanes = uint(MOSS_BATCH / 4);
const uint packedStep = packedInner;

// Weight columns and the four samples of each lane form contiguous groups.
shared vec4 matrixTile[MOSS_INNER][MOSS_ROWS / 4 + 1];
shared vec4 inputTile[MOSS_INNER][MOSS_BATCH / 4 + 1];

vec4 decodeWeight(uint index) {
#ifdef MOSS_MATMUL_I8
    int raw = int(weights[index]);
    return vec4(float(bitfieldExtract(raw, 0, 8)), float(bitfieldExtract(raw, 8, 8)),
                float(bitfieldExtract(raw, 16, 8)), float(bitfieldExtract(raw, 24, 8)));
#else
    uvec2 packed = weights[index];
    return vec4(unpackHalf2x16(packed.x), unpackHalf2x16(packed.y));
#endif
}

void main() {
    uint rowBase = gl_WorkGroupID.x * rowTile;
    uint sampleBase = gl_WorkGroupID.y * sampleTile;
    uint firstColumn = gl_LocalInvocationID.x * 4u;
    uint firstSample = gl_LocalInvocationID.y;
    vec4 sums[4];
    [[unroll]] for (uint s = 0u; s < 4u; ++s) sums[s] = vec4(0.0);

    for (uint start = 0u; start < p.cols; start += inner) {
        [[unroll]] for (uint offset = gl_LocalInvocationIndex; offset < rowTile * packedInner; offset += lanes) {
            uint row = offset / packedInner;
            uint packed = offset % packedInner;
            uint vectorIndex = ((rowBase + row) * p.cols + start) / 4u + packed;
            vec4 values = decodeWeight(vectorIndex);
            uint k = packed;
            matrixTile[k][row / 4u][row % 4u] = values.x;
            matrixTile[k + packedStep][row / 4u][row % 4u] = values.y;
            matrixTile[k + 2u * packedStep][row / 4u][row % 4u] = values.z;
            matrixTile[k + 3u * packedStep][row / 4u][row % 4u] = values.w;
        }
        [[unroll]] for (uint offset = gl_LocalInvocationIndex; offset < sampleTile * packedInner; offset += lanes) {
            uint sampleOffset = offset / packedInner;
            uint sampleIndex = sampleBase + sampleOffset;
            uint packed = offset % packedInner;
            uint vectorIndex = (sampleIndex * p.cols + start) / 4u + packed;
            vec4 values = sampleIndex < p.batch ? inputs[vectorIndex] : vec4(0);
            uint k = packed;
            inputTile[k][sampleOffset % sampleLanes][sampleOffset / sampleLanes] = values.x;
            inputTile[k + packedStep][sampleOffset % sampleLanes][sampleOffset / sampleLanes] = values.y;
            inputTile[k + 2u * packedStep][sampleOffset % sampleLanes][sampleOffset / sampleLanes] = values.z;
            inputTile[k + 3u * packedStep][sampleOffset % sampleLanes][sampleOffset / sampleLanes] = values.w;
        }
        barrier();
        // Preserve the exact accumulation order for every output lane.
        [[unroll]] for (uint k = 0u; k < inner; ++k) {
            // Separate the four packed K components while writing shared
            // memory. Adjacent lanes then write adjacent banks.
            uint physicalK = (k % 4u) * packedInner + k / 4u;
            vec4 w = matrixTile[physicalK][gl_LocalInvocationID.x];
            vec4 x = inputTile[physicalK][firstSample];
            [[unroll]] for (uint s = 0u; s < 4u; ++s) sums[s] = fma(vec4(x[s]), w, sums[s]);
        }
        barrier();
    }
#ifdef MOSS_MATMUL_I8
    vec4 scale = scales[(rowBase + firstColumn) / 4u];
#endif
    [[unroll]] for (uint s = 0u; s < 4u; ++s) {
        uint sampleIndex = sampleBase + firstSample + s * sampleLanes;
        if (sampleIndex < p.batch) {
            uint dest = (sampleIndex * p.rows + rowBase + firstColumn) / 4u;
#ifdef MOSS_MATMUL_I8
            outputs[dest] = sums[s] * scale;
#else
            outputs[dest] = sums[s];
#endif
        }
    }
}
