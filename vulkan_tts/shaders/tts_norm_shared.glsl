shared float s_in[2112];
shared float s_warp[8];

float fp16(float value) {
    return unpackHalf2x16(packHalf2x16(vec2(value, 0.0))).x;
}

uint smemIdx(uint i) {
    return i + (i >> 5u);
}

void computeNormToShared(uint cols, bool roundInput, bool halfVariance) {
    const uint tid = gl_LocalInvocationID.x;
    const uint wgSize = gl_WorkGroupSize.x;
    const uint numWarps = wgSize >> 5u;
    float sum = 0.0;
    for (uint i = tid; i < cols; i += wgSize) {
        float v = inputX[i];
        if (roundInput) v = fp16(v);
        float sq = v * v;
        sum += halfVariance ? fp16(sq) : sq;
    }
    float warpSum = subgroupAdd(sum);
    if (subgroupElect()) s_warp[gl_SubgroupID] = warpSum;
    barrier();
    float total = 0.0;
    for (uint w = 0u; w < numWarps; ++w) total += s_warp[w];
    float mean = total / float(cols);
    float scale = halfVariance ? fp16(inversesqrt(fp16(fp16(mean) + 1e-6))) : inversesqrt(mean + 1e-6);
    for (uint i = tid; i < cols; i += wgSize) {
        float v = inputX[i];
        if (roundInput) v = fp16(v);
        s_in[smemIdx(i)] = fp16(fp16(v * scale) * normWeight[i]);
    }
    barrier();
}
