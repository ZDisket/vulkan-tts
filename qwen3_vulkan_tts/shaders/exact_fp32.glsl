// Vulkan allows approximate FP32 division and square root. A one-ulp
// difference in row statistics can propagate through the decoder.
// Long division retains the remainder to round the normal quotient to nearest.
float exactQuotient(float numerator, float denominator) {
    uint a = floatBitsToUint(numerator);
    uint b = floatBitsToUint(denominator);
    uint expA = (a >> 23u) & 255u;
    uint expB = (b >> 23u) & 255u;
    if (expA == 0u || expB == 0u || expA == 255u || expB == 255u) {
        return numerator / denominator;
    }
    uint divisor = 0x800000u | (b & 0x7fffffu);
    uint dividend = 0x800000u | (a & 0x7fffffu);
    int exponent = int(expA) - int(expB) + 127;
    if (dividend < divisor) {
        dividend <<= 1u;
        exponent--;
    }
    uint remainder = dividend - divisor;
    uint quotient = 1u;
    for (uint i = 0u; i < 23u; ++i) {
        remainder <<= 1u;
        quotient <<= 1u;
        if (remainder >= divisor) {
            remainder -= divisor;
            quotient++;
        }
    }
    if (2u * remainder > divisor || (2u * remainder == divisor && (quotient & 1u) != 0u)) quotient++;
    if (quotient == 0x1000000u) {
        quotient >>= 1u;
        exponent++;
    }
    if (exponent <= 0 || exponent >= 255) return numerator / denominator;
    uint sign = (a ^ b) & 0x80000000u;
    return uintBitsToFloat(sign | (uint(exponent) << 23u) | (quotient & 0x7fffffu));
}

// With an even exponent, the desired significand is sqrt(mantissa << 23).
// Its 48-bit radicand and comparison squares fit in pairs of 32-bit words.
float exactSqrt(float value) {
    uint bits = floatBitsToUint(value);
    uint biased = bits >> 23u;
    if (biased == 0u || biased >= 255u) return sqrt(value);
    int exponent = int(biased) - 127;
    uint mantissa = (bits & 0x7fffffu) | 0x800000u;
    if ((exponent & 1) != 0) {
        mantissa <<= 1u;
        exponent--;
    }
    uint high = mantissa >> 9u;
    uint low = mantissa << 23u;
    uint root = 0x800000u;
    for (uint bit = 0x400000u; bit != 0u; bit >>= 1u) {
        uint candidate = root | bit;
        uint squareHigh, squareLow;
        umulExtended(candidate, candidate, squareHigh, squareLow);
        if (squareHigh < high || (squareHigh == high && squareLow <= low)) root = candidate;
    }
    // The remainder fits in one word. An integer radicand cannot give a
    // half-integer square root, so round up when the remainder exceeds root.
    if (low - root * root > root) root++;
    exponent = exponent / 2 + 127;
    if (root == 0x1000000u) {
        root >>= 1u;
        exponent++;
    }
    return uintBitsToFloat((uint(exponent) << 23u) | (root & 0x7fffffu));
}

