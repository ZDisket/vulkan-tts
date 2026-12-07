layout(set = 0, binding = 0, std430) readonly buffer Weight { uint weight[]; };
layout(set = 0, binding = 1, std430) readonly buffer Input { float inputValue[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { float outputValue[]; };
#ifdef MOSS_CODEC_REUSE_GUARD
layout(set = 0, binding = 3, std430) buffer ProjectionGuard { uint exceptional; };
#else
layout(set = 0, binding = 3, std430) readonly buffer Scale { float scale[]; };
#endif
layout(push_constant) uniform Parameters { uint rows; uint cols; uint format; uint batch; } p;

float dotRow(uint row, uint sampleIndex, uint lane, uint lanes) {
    uint inputBase = sampleIndex * p.cols;
    uint weightBase = row * p.cols;
    float sum = 0.0;
    if (p.format == 0u && p.cols % 2u == 0u) {
        for (uint pair = lane; pair < p.cols / 2u; pair += lanes) {
            vec2 w = unpackHalf2x16(weight[weightBase / 2u + pair]);
            uint column = inputBase + pair * 2u;
            sum = fma(w.x, inputValue[column], sum);
            sum = fma(w.y, inputValue[column + 1u], sum);
        }
    } else if (p.format == 2u && p.cols % 4u == 0u) {
        for (uint quad = lane; quad < p.cols / 4u; quad += lanes) {
            int w = int(weight[weightBase / 4u + quad]);
            uint column = inputBase + quad * 4u;
            sum = fma(float(bitfieldExtract(w, 0, 8)), inputValue[column], sum);
            sum = fma(float(bitfieldExtract(w, 8, 8)), inputValue[column + 1u], sum);
            sum = fma(float(bitfieldExtract(w, 16, 8)), inputValue[column + 2u], sum);
            sum = fma(float(bitfieldExtract(w, 24, 8)), inputValue[column + 3u], sum);
        }
    } else {
        for (uint column = lane; column < p.cols; column += lanes) {
            uint index = weightBase + column;
            float value;
            if (p.format == 0u) {
                value = unpackHalf2x16(weight[index / 2u])[index % 2u];
            } else if (p.format == 2u) {
                value = float(bitfieldExtract(int(weight[index / 4u]), int(index % 4u) * 8, 8));
            } else {
                value = uintBitsToFloat(weight[index]);
            }
            sum = fma(value, inputValue[inputBase + column], sum);
        }
    }
    return sum;
}
