// Tensor Core (VK_KHR_cooperative_matrix) 64x64x32 Spectral/Pointwise GEMM core.
// Drop-in replacement for audio_spectral_64x64.glsl with identical bindings & push constants.

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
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

const uint S_STRIDE = 40u;
shared float16_t sA[64u * S_STRIDE];
shared float16_t sB[64u * S_STRIDE];
shared float sC[4u * 256u];

void store_tile(coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc,
                uint tileR, uint tileC, uint cBase, uint laneId) {
    coopMatStore(acc, sC, cBase, 16u, gl_CooperativeMatrixLayoutRowMajor);
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        uint e = laneId + i * 32u;
        uint row = tileR + (e >> 4u);
        uint c = tileC + (e & 15u);
        if (row < p.rows && c < p.out_width) {
            float value = sC[cBase + e] + bias_data[c];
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
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint warpId = tid >> 5u;
    const uint laneId = tid & 31u;
    const uint warpM = (warpId >> 1u) * 32u;
    const uint warpN = (warpId & 1u) * 32u;

    const uint row_base = gl_WorkGroupID.y * 64u;
    const uint col_base = gl_WorkGroupID.x * 64u;
    const uint stride = p.in_width >> 2u;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c00 =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c01 = c00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c10 = c00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c11 = c00;

    for (uint base = 0u; base < stride; base += 8u) {
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            uint idx = tid + i * 128u;
            uint item = idx >> 3u;
            uint col4 = idx & 7u;
            uint kOff = col4 << 2u;

            uint r = row_base + item;
            vec4 xv = r < p.rows ? input_data[r * stride + base + col4] : vec4(0.0);
#ifdef APPLY_GRN_AFFINE
            if (r < p.rows) {
                const vec4 sc = response_scale[base + col4];
                const vec4 bt = response_bias[base + col4];
                xv = xv + fma(xv, sc, bt);
            }
#endif
            f16vec4 hx = f16vec4(xv);
            uint aOff = item * S_STRIDE + kOff;
            sA[aOff + 0u] = hx.x;
            sA[aOff + 1u] = hx.y;
            sA[aOff + 2u] = hx.z;
            sA[aOff + 3u] = hx.w;

            uint co = col_base + item;
            f16vec4 hw = co < p.out_width ? f16vec4(weight_data[co * stride + base + col4]) : f16vec4(0.0);
            uint bOff = item * S_STRIDE + kOff;
            sB[bOff + 0u] = hw.x;
            sB[bOff + 1u] = hw.y;
            sB[bOff + 2u] = hw.z;
            sB[bOff + 3u] = hw.w;
        }
        barrier();

        [[unroll]] for (uint ks = 0u; ks < 32u; ks += 16u) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0, a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0, b1;
            coopMatLoad(a0, sA, (warpM + 0u) * S_STRIDE + ks, S_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, sA, (warpM + 16u) * S_STRIDE + ks, S_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, sB, (warpN + 0u) * S_STRIDE + ks, S_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, sB, (warpN + 16u) * S_STRIDE + ks, S_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
            c00 = coopMatMulAdd(a0, b0, c00);
            c01 = coopMatMulAdd(a0, b1, c01);
            c10 = coopMatMulAdd(a1, b0, c10);
            c11 = coopMatMulAdd(a1, b1, c11);
        }
        barrier();
    }

    const uint cBase = warpId * 256u;
    store_tile(c00, row_base + warpM + 0u,  col_base + warpN + 0u,  cBase, laneId);
    store_tile(c01, row_base + warpM + 0u,  col_base + warpN + 16u, cBase, laneId);
    store_tile(c10, row_base + warpM + 16u, col_base + warpN + 0u,  cBase, laneId);
    store_tile(c11, row_base + warpM + 16u, col_base + warpN + 16u, cBase, laneId);
}
