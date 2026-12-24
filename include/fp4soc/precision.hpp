#pragma once

#include <cstdint>

namespace fp4soc {

float decode_e4m3(std::uint8_t bits);
// Round to nearest, ties to even. Saturates infinities and out-of-range values.
std::uint8_t encode_e4m3(float value);

float decode_bf16(std::uint16_t bits);
std::uint16_t encode_bf16(float value);

}  // namespace fp4soc
