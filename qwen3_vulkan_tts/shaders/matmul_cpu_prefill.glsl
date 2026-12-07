layout(local_size_x = 16, local_size_y = 4) in;
#ifdef MOSS_MATMUL_CPU_I8
layout(set = 0, binding = 0, std430) readonly buffer Weight { uint weights[]; };
#else
layout(set = 0, binding = 0, std430) readonly buffer Weight { uvec2 weights[]; };
#endif
layout(set = 0, binding = 1, std430) readonly buffer Input { vec4 inputs[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { vec4 results[]; };
layout(set = 0, binding = 3, std430) readonly buffer Scale { vec4 scales[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; uint format; uint batch; } p;

shared float matrix_tile[32][65];
shared float input_tile[32][33];

void main() {
    const uint first_row = gl_WorkGroupID.x * 64u;
    const uint first_sample = gl_WorkGroupID.y * 32u;
    const uint row = gl_LocalInvocationID.x * 4u;
    const uint sample_lane = gl_LocalInvocationID.y;
    const uint lane = gl_LocalInvocationIndex;
    vec4 sum[8];
    [[unroll]] for (uint item = 0u; item < 8u; ++item) sum[item] = vec4(0.0);
    for (uint start = 0u; start < p.cols; start += 32u) {
        [[unroll]] for (uint index = lane; index < 512u; index += 64u) {
            const uint tile_row = index / 8u;
            const uint packed = index % 8u;
            const uint k = packed * 4u;
            const uint packedIndex = ((first_row + tile_row) * p.cols + start) / 4u + packed;
#ifdef MOSS_MATMUL_CPU_I8
            const int byte_pack_0 = int(weights[packedIndex]);
            matrix_tile[k + 0u][tile_row] = float(bitfieldExtract(byte_pack_0, 0, 8));
            matrix_tile[k + 1u][tile_row] = float(bitfieldExtract(byte_pack_0, 8, 8));
            matrix_tile[k + 2u][tile_row] = float(bitfieldExtract(byte_pack_0, 16, 8));
            matrix_tile[k + 3u][tile_row] = float(bitfieldExtract(byte_pack_0, 24, 8));
#else
            const vec2 half_pair_0 = unpackHalf2x16(weights[packedIndex].x);
            matrix_tile[k + 0u][tile_row] = half_pair_0.x;
            matrix_tile[k + 1u][tile_row] = half_pair_0.y;
            const vec2 half_pair_1 = unpackHalf2x16(weights[packedIndex].y);
            matrix_tile[k + 2u][tile_row] = half_pair_1.x;
            matrix_tile[k + 3u][tile_row] = half_pair_1.y;
#endif
        }
        [[unroll]] for (uint index = lane; index < 256u; index += 64u) {
            const uint tile_sample = index / 8u;
            const uint k = (index % 8u) * 4u;
            const uint item = first_sample + tile_sample;
            const uint packed_index = (item * p.cols + start + k) / 4u;
            const vec4 data_0 = item < p.batch ? inputs[packed_index + 0u] : vec4(0.0);
            input_tile[k + 0u][tile_sample] = data_0.x;
            input_tile[k + 1u][tile_sample] = data_0.y;
            input_tile[k + 2u][tile_sample] = data_0.z;
            input_tile[k + 3u][tile_sample] = data_0.w;
        }
        barrier();
        // Keep each FP32 dot product in the original ascending K order.
        [[unroll]] for (uint k = 0u; k < 32u; ++k) {
            const vec4 weights = vec4(matrix_tile[k][row], matrix_tile[k][row + 1u],
                                      matrix_tile[k][row + 2u], matrix_tile[k][row + 3u]);
            [[unroll]] for (uint item = 0u; item < 8u; ++item) {
                const float activation = input_tile[k][sample_lane + item * 4u];
                sum[item] = fma(vec4(activation), weights, sum[item]);
            }
        }
        barrier();
    }
    [[unroll]] for (uint s = 0u; s < 8u; ++s) {
        const uint item = first_sample + sample_lane + s * 4u;
        if (item < p.batch) {
            const uint index = (item * p.rows + first_row + row) / 4u;
#ifdef MOSS_MATMUL_CPU_I8
            results[index] = sum[s] * scales[(first_row + row) / 4u];
#else
            results[index] = sum[s];
#endif
        }
    }
}
