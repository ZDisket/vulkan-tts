// Preserve the first element on ties, including std::max_element's leading NaN.
bool greedyBetter(float a, uint ai, float b, uint bi) {
#ifdef MOSS_FINITE_WINNER
    if (isnan(a) || isinf(a)) return false;
#else
    if (ai == 0u && isnan(a)) return true;
    if (isnan(a) || (bi == 0u && isnan(b))) return false;
#endif
    return a > b || (a == b && ai < bi);
}
