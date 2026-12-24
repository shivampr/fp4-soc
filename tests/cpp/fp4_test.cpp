#include "fp4soc/fp4.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace {

using fp4soc::decode_fp4;
using fp4soc::encode_fp4;

TEST(Fp4Decode, CoversAllSixteenEncodings) {
  const std::vector<float> expected{0.0F,  0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                    -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
  for (std::uint8_t nibble = 0; nibble < 16; ++nibble) {
    EXPECT_FLOAT_EQ(decode_fp4(nibble), expected[nibble]);
  }
}

TEST(Fp4Decode, PreservesSignedZero) {
  EXPECT_FALSE(std::signbit(decode_fp4(0x0U)));
  EXPECT_TRUE(std::signbit(decode_fp4(0x8U)));
}

TEST(Fp4Encode, ExactValuesAndSaturation) {
  const std::vector<float> values{0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                  -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F,
                                  7.0F, -7.0F};
  const std::vector<std::uint8_t> expected{0x0U, 0x1U, 0x2U, 0x3U, 0x4U, 0x5U, 0x6U, 0x7U,
                                           0x8U, 0x9U, 0xAU, 0xBU, 0xCU, 0xDU, 0xEU, 0xFU,
                                           0x7U, 0xFU};
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(encode_fp4(values[i]), expected[i]);
  }
}

TEST(Fp4Encode, TiesChooseEvenMagnitudeCode) {
  EXPECT_EQ(encode_fp4(0.25F), 0x0U);
  EXPECT_EQ(encode_fp4(0.75F), 0x2U);
  EXPECT_EQ(encode_fp4(1.25F), 0x2U);
  EXPECT_EQ(encode_fp4(1.75F), 0x4U);
  EXPECT_EQ(encode_fp4(-0.25F), 0x8U);
  EXPECT_EQ(encode_fp4(-0.75F), 0xAU);
}

TEST(Fp4Encode, RejectsNan) {
  EXPECT_THROW(encode_fp4(std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
}

TEST(Fp4Packing, PacksLowNibbleFirstAndHandlesOddLength) {
  const std::vector<std::uint8_t> values{0x1U, 0xEU, 0x8U, 0x7U, 0xFU};
  const std::vector<std::uint8_t> packed{0xE1U, 0x78U, 0x0FU};
  EXPECT_EQ(fp4soc::pack_nibbles(values), packed);
  EXPECT_EQ(fp4soc::unpack_nibbles(packed, values.size()), values);
}

TEST(Fp4Packing, RejectsInvalidInputs) {
  EXPECT_THROW(fp4soc::pack_nibbles({0x10U}), std::invalid_argument);
  EXPECT_THROW(fp4soc::unpack_nibbles({0x00U}, 3U), std::invalid_argument);
}

}  // namespace
