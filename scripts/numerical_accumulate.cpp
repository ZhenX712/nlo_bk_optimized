// Diagnostic only. Each binary64 term is an integer multiple of 2^-1074.
// Return the exact signed integer in 68 little-endian base-2^32 limbs.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
extern "C" int accumulate(int n, const double *kernel, const double *mass,
                          double *kahan, std::uint32_t *out) {
    // At most 2^31 terms of < 2^(53+31) units in each signed 128-bit bin.
    __int128 bins[68] = {};
    double total = 0.0, correction = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = kernel[i] * mass[i];
        const double y = x - correction;
        const double next = total + y;
        correction = (next - total) - y;
        total = next;
        std::uint64_t raw;
        std::memcpy(&raw, &x, sizeof(raw));
        const int exponent = int((raw >> 52) & 2047);
        if (exponent == 2047) return 1;
        const auto leading = std::uint64_t(1) << 52;
        const int shift = exponent ? exponent - 1 : 0;
        const auto mantissa = (raw & (leading - 1)) | (exponent ? leading : 0);
        const __int128 value = __int128(mantissa) << (shift % 32);
        bins[shift / 32] += (raw >> 63) ? -value : value;
    }
    for (int i = 0; i < 68; ++i) {
        out[i] = std::uint32_t(bins[i]);
        if (i < 67) bins[i + 1] += bins[i] >> 32;
    }
    *kahan = total;
    return !std::isfinite(total);
}
