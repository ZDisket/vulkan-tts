#include "audio_gelu.glsl"

// Matrix multiplication for channel-last 1x1 audio convolutions. Each thread
// accumulates a 2x2 patch of a 16x16 output tile.
layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer InputData { float input_data[]; };
layout(std430, binding = 1) readonly buffer WeightData { float weight_data[]; };
layout(std430, binding = 2) readonly buffer BiasData { float bias_data[]; };
layout(std430, binding = 3) writeonly buffer OutputData { float output_data[]; };
layout(push_constant) uniform Parameters { uint rows; uint in_width; uint out_width; uint activation; } p;
shared float input_tile[16][17];
shared float weight_tile[16][17];

void store_value(uint row, uint column, float value) {
    if (row >= p.rows || column >= p.out_width) return;
    value += bias_data[column];
#ifdef MOSS_AUDIO_SPECTRAL_LAYOUT
    // Within each time row the projection produces [channel, frequency].
    // Store in the layout consumed by the two-dimensional stack.
    const uint spectral_column = (column % 21u) * 128u + column / 21u;
    output_data[row * p.out_width + spectral_column] = value;
#else
    output_data[row * p.out_width + column] = p.activation != 0 ? gelu(value) : value;
#endif
}

void main() {
    const uint row_base = gl_WorkGroupID.y * 16;
    const uint column_base = gl_WorkGroupID.x * 16;
    const uint r = gl_LocalInvocationID.y;
    const uint c = gl_LocalInvocationID.x;
    vec4 sum = vec4(0.0);
    for (uint base = 0; base < p.in_width; base += 16) {
        for (uint pos = gl_LocalInvocationIndex; pos < 256; pos += 64) {
            uint tile_r = pos / 16;
            uint tile_c = pos % 16;
            uint ck = base + tile_c;
            uint ri = row_base + tile_r;
            uint wc = column_base + tile_r;
#ifdef MOSS_AUDIO_SPECTRAL_SLICE
            // The fourth push constant is the first source row for spectral slices.
            input_tile[tile_r][tile_c] = ri < p.rows && ck < p.in_width
                ? input_data[(ri + p.activation) * p.in_width + ck] : 0.0;
#else
            input_tile[tile_r][tile_c] = ri < p.rows && ck < p.in_width ? input_data[ri * p.in_width + ck] : 0.0;
#endif
            weight_tile[tile_r][tile_c] = wc < p.out_width && ck < p.in_width ? weight_data[wc * p.in_width + ck] : 0.0;
        }
        barrier();
        for (uint k = 0; k < 16; ++k) {
            vec2 x = vec2(input_tile[r][k], input_tile[r + 8][k]);
            vec2 w = vec2(weight_tile[c][k], weight_tile[c + 8][k]);
            sum = fma(x.xxyy, w.xyxy, sum);
        }
        barrier();
    }
    store_value(row_base + r, column_base + c, sum.x);
    store_value(row_base + r, column_base + c + 8, sum.y);
    store_value(row_base + r + 8, column_base + c, sum.z);
    store_value(row_base + r + 8, column_base + c + 8, sum.w);
}
