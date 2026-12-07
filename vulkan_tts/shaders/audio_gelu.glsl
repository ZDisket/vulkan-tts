float gelu(float x) {
    float z = abs(x) * 0.7071067811865475;
    float t = 1.0 / (1.0 + 0.3275911 * z);
    float polynomial = fma(fma(fma(fma(1.061405429, t, -1.453152027), t, 1.421413741), t, -0.284496736), t, 0.254829592);
    float cdf = 0.5 * t * polynomial * exp(-z * z);
    return x * (x < 0.0 ? cdf : 1.0 - cdf);
}
