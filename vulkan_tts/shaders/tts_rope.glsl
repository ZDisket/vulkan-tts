float fp16(float value) {
    return unpackHalf2x16(packHalf2x16(vec2(value, 0.0))).x;
}

vec2 rotatePair(float low, float high, uint position, uint column) {
    float c = rotations[position * 128u + column];
    float s = rotations[position * 128u + 64u + column];
    return vec2(fp16(fp16(low * c) - fp16(high * s)), fp16(fp16(high * c) + fp16(low * s)));
}
