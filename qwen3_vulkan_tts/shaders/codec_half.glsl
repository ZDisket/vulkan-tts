// Keep binary16 rounding observable across drivers even when the rounded
// value is widened immediately. The low-magnitude case uses units of 2^-24.
float halfRound(float x) {
    uint bits = floatBitsToUint(x);
    uint mag = bits & 0x7fffffffu;
    uint sign = bits & 0x80000000u;
    if (mag >= 0x477ff000u)
        return uintBitsToFloat(sign | (mag > 0x7f800000u ? 0x7fc00000u : 0x7f800000u));
    if (mag >= 0x38800000u)
        return uintBitsToFloat((bits + 4095u + ((bits >> 13u) & 1u)) & ~8191u);
    if (mag <= 0x33000000u) return uintBitsToFloat(sign);
    uint mantissa = (mag & 0x7fffffu) | 0x800000u;
    uint shift = 126u - (mag >> 23u);
    uint rounded = (mantissa + ((1u << (shift - 1u)) - 1u) + ((mantissa >> shift) & 1u)) >> shift;
    return uintBitsToFloat(sign | floatBitsToUint(float(rounded) * (1.0 / 16777216.0)));
}

