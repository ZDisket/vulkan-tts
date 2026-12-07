#pragma once

namespace moss {

// GPU normalization and RoPE preserve the separately rounded operations
// of the scalar reference. Check the host compiler's contraction behavior
// on the same expression forms. The exact product is 1 + 2^-22 + 2^-46,
// while its rounded FP32 value is 1 + 2^-22.
inline const bool reference_separate_mul_add = [] {
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
    return false;
#else
    volatile float factor = 0x1.000002p0f;
    volatile float rounded = 0x1.000004p0f;
    volatile float unit = 1.0f;
    const float a = factor, b = rounded, one = unit;
    const float sum = -b + a * a;
    const float rotateLeft = a * a - b * one;
    const float rotateRight = b * one - a * a;
    return sum == 0.0f && rotateLeft == 0.0f && rotateRight == 0.0f;
#endif
}();

}  // namespace moss
