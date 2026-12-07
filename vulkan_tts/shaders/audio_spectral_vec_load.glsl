layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer InputData { vec4 input_data[]; };
layout(std430, binding = 1) readonly buffer WeightData { vec4 weight_data[]; };
layout(std430, binding = 2) readonly buffer BiasData { float bias_data[]; };
layout(std430, binding = 3) writeonly buffer OutputData { float output_data[]; };
#ifdef APPLY_GRN_AFFINE
layout(std430, binding = 4) readonly buffer ResponseScale { vec4 response_scale[]; };
layout(std430, binding = 5) readonly buffer ResponseBias { vec4 response_bias[]; };
#endif
#ifdef APPLY_RESIDUAL_SCALE
layout(std430, binding = 6) readonly buffer LayerScale { float layer_scale[]; };
layout(std430, binding = 7) buffer ResidualData { float residual_data[]; };
#endif
layout(push_constant) uniform Parameters { uint rows; uint in_width; uint out_width; uint activation; } p;

// Each shared load fetches the next four K values for one output lane.
// The padding retains the original scratch footprint.
shared vec4 input_tile[8][33];
shared vec4 weight_tile[8][33];

void store(uint row, uint column, vec4 sum) {
    if (row >= p.rows) return;
    for (uint i = 0; i < 4; ++i) {
        const uint c = column + i * 8;
        float value = sum[i] + bias_data[c];
#ifdef APPLY_RESIDUAL_SCALE
        const uint dst = row * p.out_width + c;
        residual_data[dst] = fma(value, layer_scale[c], residual_data[dst]);
#elif defined(APPLY_GRN_AFFINE)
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
    const uint stride = p.in_width / 4;
    vec4 sum0 = vec4(0.0);
    vec4 sum1 = vec4(0.0);
    vec4 sum2 = vec4(0.0);
    vec4 sum3 = vec4(0.0);
    for (uint base = 0; base < stride; base += 8) {
#ifdef APPLY_GRN_AFFINE
        const uint channel = base + lane % 8;
        const vec4 scale = response_scale[channel];
        const vec4 beta = response_bias[channel];
#endif
        [[unroll]] for (uint pos = lane; pos < 32 * 8; pos += 64) {
            const uint item = pos / 8;
            const uint k = pos % 8;
            const uint row = row_base + item;
            vec4 loaded = vec4(0.0);
            if (row < p.rows) {
                const vec4 value = input_data[row * stride + base + k];
#ifdef APPLY_GRN_AFFINE
                precise vec4 term = value * scale;
                term += beta;
                precise vec4 transformed = value + term;
                loaded = transformed;
#else
                loaded = value;
#endif
            }
            input_tile[k][item] = loaded;
            weight_tile[k][item] = weight_data[(column_base + item) * stride + base + k];
        }
        barrier();
        [[dont_unroll]] for (uint k = 0; k < 8; ++k) {
            const vec4 a0 = input_tile[k][r];
            const vec4 a1 = input_tile[k][r + 8];
            const vec4 a2 = input_tile[k][r + 16];
            const vec4 a3 = input_tile[k][r + 24];
            const vec4 w0 = weight_tile[k][c];
            const vec4 w1 = weight_tile[k][c + 8];
            const vec4 w2 = weight_tile[k][c + 16];
            const vec4 w3 = weight_tile[k][c + 24];
            [[unroll]] for (uint i = 0; i < 4; ++i) {
                const vec4 weights = vec4(w0[i], w1[i], w2[i], w3[i]);
                sum0 = fma(vec4(a0[i]), weights, sum0);
                sum1 = fma(vec4(a1[i]), weights, sum1);
                sum2 = fma(vec4(a2[i]), weights, sum2);
                sum3 = fma(vec4(a3[i]), weights, sum3);
            }
        }
        barrier();
    }
    store(row_base + r, column_base + c, sum0);
    store(row_base + r + 8, column_base + c, sum1);
    store(row_base + r + 16, column_base + c, sum2);
    store(row_base + r + 24, column_base + c, sum3);
}
