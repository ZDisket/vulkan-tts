// Shared 64x64x32 FP16->FP32 Vulkan Cooperative Matrix (Tensor Core) GEMM core.
// Computes Output[batch, rows] = Input[batch, cols] * Weight[rows, cols]^T
// Requires VK_KHR_cooperative_matrix (16x16x16 F16*F16+F32->F32, subgroupSize=32).

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

#ifdef MOSS_COOP_I8
layout(set = 0, binding = 0, std430) readonly buffer Weight { uint weights[]; };
#else
layout(set = 0, binding = 0, std430) readonly buffer Weight { f16vec4 weights[]; };
#endif
layout(set = 0, binding = 1, std430) readonly buffer Input { vec4 inputs[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { float outputs[]; };
#ifdef MOSS_COOP_I8
layout(set = 0, binding = 3, std430) readonly buffer Scale { float scales[]; };
#endif

layout(push_constant) uniform Parameters {
    uint rows;
    uint cols;
    uint format;
    uint batch;
} p;

const uint S_STRIDE = 40u; // 32 + 8 padding (80 bytes, 16-byte aligned, avoids bank conflicts)
shared float16_t sA[64u * S_STRIDE];
shared float16_t sB[64u * S_STRIDE];
shared float sC[4u * 256u];

void store_tile(coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc,
                uint tileM, uint tileN, uint cBase, uint laneId) {
    coopMatStore(acc, sC, cBase, 16u, gl_CooperativeMatrixLayoutRowMajor);
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        uint e = laneId + i * 32u;
        uint gm = tileM + (e >> 4u);
        uint gn = tileN + (e & 15u);
        if (gm < p.batch && gn < p.rows) {
            float v = sC[cBase + e];
#ifdef MOSS_COOP_I8
            v *= scales[gn];
#endif
            outputs[gm * p.rows + gn] = v;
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

    const uint nBase = gl_WorkGroupID.x * 64u;
    const uint mBase = gl_WorkGroupID.y * 64u;
    const uint cols4 = p.cols >> 2u;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c00 =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c01 = c00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c10 = c00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c11 = c00;

    for (uint kBase = 0u; kBase < p.cols; kBase += 32u) {
        const uint kBase4 = kBase >> 2u;
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            uint idx = tid + i * 128u; // 0..511 -> 64 rows x 8 vec4
            uint row = idx >> 3u;
            uint col4 = idx & 7u;
            uint kOff = col4 << 2u;

            uint m = mBase + row;
            f16vec4 xv = (m < p.batch) ? f16vec4(inputs[m * cols4 + kBase4 + col4]) : f16vec4(0.0);
            uint aOff = row * S_STRIDE + kOff;
            sA[aOff + 0u] = xv.x;
            sA[aOff + 1u] = xv.y;
            sA[aOff + 2u] = xv.z;
            sA[aOff + 3u] = xv.w;

            uint n = nBase + row;
            f16vec4 wv = f16vec4(0.0);
            if (n < p.rows) {
#ifdef MOSS_COOP_I8
                int raw = int(weights[n * cols4 + kBase4 + col4]);
                wv = f16vec4(float16_t(bitfieldExtract(raw, 0, 8)),
                             float16_t(bitfieldExtract(raw, 8, 8)),
                             float16_t(bitfieldExtract(raw, 16, 8)),
                             float16_t(bitfieldExtract(raw, 24, 8)));
#else
                wv = weights[n * cols4 + kBase4 + col4];
#endif
            }
            uint bOff = row * S_STRIDE + kOff;
            sB[bOff + 0u] = wv.x;
            sB[bOff + 1u] = wv.y;
            sB[bOff + 2u] = wv.z;
            sB[bOff + 3u] = wv.w;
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
    store_tile(c00, mBase + warpM + 0u,  nBase + warpN + 0u,  cBase, laneId);
    store_tile(c01, mBase + warpM + 0u,  nBase + warpN + 16u, cBase, laneId);
    store_tile(c10, mBase + warpM + 16u, nBase + warpN + 0u,  cBase, laneId);
    store_tile(c11, mBase + warpM + 16u, nBase + warpN + 16u, cBase, laneId);
}
