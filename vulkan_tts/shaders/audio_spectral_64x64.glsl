layout(local_size_x = 16, local_size_y = 8) in;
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

shared vec4 input_tile[4][65];
shared vec4 weight_tile[4][65];

void store_row(uint row, uint col, vec4 sum) {
    if (row >= p.rows) return;
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        const uint c = col + i * 16u;
        float value = sum[i] + bias_data[c];
#ifdef APPLY_RESIDUAL_SCALE
        const uint dst = p.activation + row * p.out_width + c;
        residual_data[dst] = fma(value, layer_scale[c], residual_data[dst]);
#elif defined(APPLY_GRN_AFFINE)
        output_data[row * p.out_width + c] = value;
#else
        output_data[row * p.out_width + c] = p.activation != 0u ? gelu(value) : value;
#endif
    }
}

void main() {
    const uint row_base = gl_WorkGroupID.y * 64u;
    const uint col_base = gl_WorkGroupID.x * 64u;
    const uint r = gl_LocalInvocationID.y;
    const uint c = gl_LocalInvocationID.x;
    const uint lane = gl_LocalInvocationIndex;
    const uint stride = p.in_width >> 2u;

    vec4 sum0 = vec4(0.0); vec4 sum1 = vec4(0.0);
    vec4 sum2 = vec4(0.0); vec4 sum3 = vec4(0.0);
    vec4 sum4 = vec4(0.0); vec4 sum5 = vec4(0.0);
    vec4 sum6 = vec4(0.0); vec4 sum7 = vec4(0.0);

    const uint load_item0 = lane >> 2u;
    const uint load_k = lane & 3u;
    const uint load_item1 = load_item0 + 32u;

    for (uint base = 0u; base < stride; base += 4u) {
#ifdef APPLY_GRN_AFFINE
        const vec4 sc = response_scale[base + load_k];
        const vec4 bt = response_bias[base + load_k];
#endif
        const uint r0 = row_base + load_item0;
        const uint r1 = row_base + load_item1;
        vec4 in0 = r0 < p.rows ? input_data[r0 * stride + base + load_k] : vec4(0.0);
        vec4 in1 = r1 < p.rows ? input_data[r1 * stride + base + load_k] : vec4(0.0);
#ifdef APPLY_GRN_AFFINE
        if (r0 < p.rows) in0 = in0 + fma(in0, sc, bt);
        if (r1 < p.rows) in1 = in1 + fma(in1, sc, bt);
#endif
        input_tile[load_k][load_item0] = in0;
        input_tile[load_k][load_item1] = in1;
        weight_tile[load_k][load_item0] = weight_data[(col_base + load_item0) * stride + base + load_k];
        weight_tile[load_k][load_item1] = weight_data[(col_base + load_item1) * stride + base + load_k];
        barrier();

        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            const vec4 a0 = input_tile[k][r + 0u];
            const vec4 a1 = input_tile[k][r + 8u];
            const vec4 a2 = input_tile[k][r + 16u];
            const vec4 a3 = input_tile[k][r + 24u];
            const vec4 a4 = input_tile[k][r + 32u];
            const vec4 a5 = input_tile[k][r + 40u];
            const vec4 a6 = input_tile[k][r + 48u];
            const vec4 a7 = input_tile[k][r + 56u];
            const vec4 w0 = weight_tile[k][c + 0u];
            const vec4 w1 = weight_tile[k][c + 16u];
            const vec4 w2 = weight_tile[k][c + 32u];
            const vec4 w3 = weight_tile[k][c + 48u];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                const vec4 w = vec4(w0[i], w1[i], w2[i], w3[i]);
                sum0 = fma(vec4(a0[i]), w, sum0);
                sum1 = fma(vec4(a1[i]), w, sum1);
                sum2 = fma(vec4(a2[i]), w, sum2);
                sum3 = fma(vec4(a3[i]), w, sum3);
                sum4 = fma(vec4(a4[i]), w, sum4);
                sum5 = fma(vec4(a5[i]), w, sum5);
                sum6 = fma(vec4(a6[i]), w, sum6);
                sum7 = fma(vec4(a7[i]), w, sum7);
            }
        }
        barrier();
    }

    store_row(row_base + r + 0u,  col_base + c, sum0);
    store_row(row_base + r + 8u,  col_base + c, sum1);
    store_row(row_base + r + 16u, col_base + c, sum2);
    store_row(row_base + r + 24u, col_base + c, sum3);
    store_row(row_base + r + 32u, col_base + c, sum4);
    store_row(row_base + r + 40u, col_base + c, sum5);
    store_row(row_base + r + 48u, col_base + c, sum6);
    store_row(row_base + r + 56u, col_base + c, sum7);
}
