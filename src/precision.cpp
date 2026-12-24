#include "fp4soc/precision.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace fp4soc {

static_assert(sizeof(float) == sizeof(std::uint32_t) &&
              std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::digits == 24);

float decode_e4m3(std::uint8_t bits) {
  const int exponent = (bits >> 3) & 15;
  const int fraction = bits & 7;
  if (exponent == 15 && fraction == 7) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float magnitude =
      exponent == 0
          ? std::ldexp(static_cast<float>(fraction), -9)
          : std::ldexp(static_cast<float>(8 + fraction), exponent - 10);
  return (bits & 128) != 0 ? -magnitude : magnitude;
}

std::uint8_t encode_e4m3(float value) {
  const unsigned sign = std::signbit(value) ? 128 : 0;
  if (std::isnan(value)) {
    return static_cast<std::uint8_t>(sign | 127);
  }
  const float magnitude = std::fabs(value);
  unsigned low = 0;
  unsigned high = 126;
  while (low < high) {
    const unsigned mid = (low + high) / 2;
    const float boundary = (decode_e4m3(mid) + decode_e4m3(mid + 1)) / 2;
    if (magnitude < boundary || (magnitude == boundary && mid % 2 == 0)) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return static_cast<std::uint8_t>(sign | low);
}

float decode_bf16(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

std::uint16_t encode_bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
  }
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >>
                                    16);
}

}  // namespace fp4soc
