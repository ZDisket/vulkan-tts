layout(set = 0, binding = 0, std430) readonly buffer Weight { uint weight[]; };
layout(set = 0, binding = 1, std430) readonly buffer Input { float inputValue[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Output { float outputValue[]; };
layout(set = 0, binding = 3, std430) readonly buffer Scale { float scale[]; };
layout(push_constant) uniform Parameters { uint rows; uint cols; uint format; uint batch; } p;

float loadWeight(uint row, uint column) {
    if (row >= p.rows || column >= p.cols) {
        return 0.0;
    }
    uint index = row * p.cols + column;
    if (p.format == 0u) {
        return unpackHalf2x16(weight[index / 2u])[index % 2u];
    }
    if (p.format == 2u) {
        return float(bitfieldExtract(int(weight[index / 4u]), 8 * int(index % 4u), 8));
    }
    return uintBitsToFloat(weight[index]);
}

void storeOutput(uint row, uint sampleIndex, float value) {
    if (row < p.rows && sampleIndex < p.batch) {
        outputValue[sampleIndex * p.rows + row] = value * (p.format == 2u ? scale[row] : 1.0);
    }
}

