layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer InputData { float input_data[]; };
layout(std430, binding = 1) readonly buffer WeightData { float weight_data[]; };
layout(std430, binding = 2) readonly buffer BiasData { float bias_data[]; };
layout(std430, binding = 3) writeonly buffer OutputData { float output_data[]; };
#ifdef APPLY_GRN_AFFINE
layout(std430, binding = 4) readonly buffer ResponseScale { float response_scale[]; };
layout(std430, binding = 5) readonly buffer ResponseBias { float response_bias[]; };
#endif
layout(push_constant) uniform Parameters { uint rows; uint in_width; uint out_width; uint activation; } p;
shared float input_tile[32][33];
shared float weight_tile[32][33];

void store(uint row, uint column, vec4 sum) {
    if (row >= p.rows) return;
    for (uint i = 0; i < 4; ++i) {
        const uint c = column + i * 8;
        float value = sum[i] + bias_data[c];
#ifdef APPLY_GRN_AFFINE
        output_data[row * p.out_width + c] = value;
#else
        output_data[row * p.out_width + c] = p.activation != 0 ? gelu(value) : value;
#endif
    }
}

void main() {
    const uint row_base = gl_WorkGroupID.y * 32;
    const uint column_base = gl_WorkGroupID.x * 32;
    const uint r = gl_LocalInvocationID.y;
    const uint c = gl_LocalInvocationID.x;
    const uint lane = gl_LocalInvocationIndex;
    vec4 sum0 = vec4(0.0);
    vec4 sum1 = vec4(0.0);
    vec4 sum2 = vec4(0.0);
    vec4 sum3 = vec4(0.0);
    for (uint base = 0; base < p.in_width; base += 32) {
#ifdef APPLY_GRN_AFFINE
        const uint k = lane % 32;
        const uint channel = base + k;
        const float scale = response_scale[channel];
        const float beta = response_bias[channel];
        for (uint pos = lane; pos < 1024; pos += 64) {
            const uint row = pos / 32;
            const uint source_row = row_base + row;
            float tile_value = 0.0;
            if (source_row < p.rows) {
                const float value = input_data[source_row * p.in_width + channel];
                // Match the three rounded FP32 operations of the stored affine pass.
                precise float term = value * scale;
                term += beta;
                precise float transformed = value + term;
                tile_value = transformed;
            }
            input_tile[row][k] = tile_value;
        }
#else
        for (uint pos = lane; pos < 1024; pos += 64) {
            const uint row = pos / 32;
            const uint k = pos % 32;
            const uint source_row = row_base + row;
            input_tile[row][k] = source_row < p.rows ? input_data[source_row * p.in_width + base + k] : 0.0;
        }
#endif
        for (uint pos = lane; pos < 1024; pos += 64) {
            const uint column = pos / 32;
            const uint k = pos % 32;
            weight_tile[column][k] = weight_data[(column_base + column) * p.in_width + base + k];
        }
        barrier();
        [[unroll]] for (uint k = 0; k < 32; ++k) {
            const vec4 weight = vec4(weight_tile[c + 0][k], weight_tile[c + 8][k], weight_tile[c + 16][k], weight_tile[c + 24][k]);
            sum0 = fma(vec4(input_tile[r + 0][k]), weight, sum0);
            sum1 = fma(vec4(input_tile[r + 8][k]), weight, sum1);
            sum2 = fma(vec4(input_tile[r + 16][k]), weight, sum2);
            sum3 = fma(vec4(input_tile[r + 24][k]), weight, sum3);
        }
        barrier();
    }
    store(row_base + r + 0, column_base + c, sum0);
    store(row_base + r + 8, column_base + c, sum1);
    store(row_base + r + 16, column_base + c, sum2);
    store(row_base + r + 24, column_base + c, sum3);
}
