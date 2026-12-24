#include "fp4soc/gemm.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "fp4soc/precision.hpp"

namespace {

using namespace fp4soc;

TEST(E4m3, FiniteRangeAndSpecialEncodings) {
  EXPECT_EQ(decode_e4m3(0x01), 0.001953125F);
  EXPECT_EQ(decode_e4m3(0x07), 0.013671875F);
  EXPECT_EQ(decode_e4m3(0x08), 0.015625F);
  EXPECT_EQ(decode_e4m3(0x38), 1.0F);
  EXPECT_EQ(decode_e4m3(0x7e), 448.0F);
  EXPECT_EQ(decode_e4m3(0xfe), -448.0F);
  EXPECT_TRUE(std::signbit(decode_e4m3(0x80)));
  for (unsigned code = 0; code < 256; ++code) {
    const float value = decode_e4m3(code);
    if (code == 0x7f || code == 0xff) {
      EXPECT_TRUE(std::isnan(value));
    } else {
      EXPECT_EQ(encode_e4m3(value), code);
    }
  }
}

TEST(E4m3, RoundsTiesAndSaturates) {
  EXPECT_EQ(encode_e4m3(0.0009765625F), 0x00);
  EXPECT_EQ(encode_e4m3(0.0146484375F), 0x08);
  EXPECT_EQ(encode_e4m3(1.0625F), 0x38);
  EXPECT_EQ(encode_e4m3(-1.1875F), 0xba);
  EXPECT_EQ(encode_e4m3(1.0e10F), 0x7e);
  EXPECT_EQ(encode_e4m3(-std::numeric_limits<float>::infinity()), 0xfe);
  EXPECT_TRUE(std::isnan(decode_e4m3(encode_e4m3(std::nanf("")))));
}

TEST(Bf16, RoundsTiesAndPreservesSpecialValues) {
  EXPECT_EQ(encode_bf16(1.00390625F), 0x3f80);
  EXPECT_EQ(encode_bf16(1.01171875F), 0x3f82);
  EXPECT_EQ(encode_bf16(-0.0F), 0x8000);
  EXPECT_EQ(encode_bf16(std::numeric_limits<float>::infinity()), 0x7f80);
  EXPECT_TRUE(std::isnan(decode_bf16(encode_bf16(std::nanf("")))));
  EXPECT_EQ(decode_bf16(0x0001), std::ldexp(1.0F, -133));
}

TEST(Nvfp4Gemm, RectangularWithIndependentScalesAndPoisonedPadding) {
  Nvfp4Matrix a{
      2, 17, std::vector<std::uint8_t>(32), {0x40, 0x30, 0x40, 0x30}, 2.0F};
  Nvfp4Matrix b{3,
                17,
                std::vector<std::uint8_t>(48),
                {0x30, 0x48, 0x30, 0x48, 0x30, 0x48},
                0.5F};
  a.packed[0] = 0x04;
  a.packed[8] = 0x72;
  a.packed[16] = 0x0c;
  a.packed[24] = 0x74;
  b.packed[0] = 0x02;
  b.packed[8] = 0x7c;
  b.packed[24] = 0x71;
  b.packed[32] = 0x04;
  b.packed[40] = 0x70;
  const std::vector<std::uint16_t> expected{0xc000, 0x3f80, 0x4080,
                                            0xc120, 0x4000, 0xc080};
  EXPECT_EQ(nvfp4_gemm(a, b, {1, 2, 5}), expected);
  EXPECT_EQ(nvfp4_gemm(a, b, {30, 30, 30}), expected);
  EXPECT_EQ(nvfp4_gemm(a, b, {2, 1, 16}), expected);
}

TEST(Nvfp4Gemm, ZeroScaleAndEmptyReduction) {
  Nvfp4Matrix a{1, 1, std::vector<std::uint8_t>(8, 0x77), {0}};
  Nvfp4Matrix b{1, 1, std::vector<std::uint8_t>(8, 0x77), {0x38}};
  EXPECT_EQ(nvfp4_gemm(a, b), (std::vector<std::uint16_t>{0}));
  EXPECT_EQ(nvfp4_gemm({2, 0, {}, {}}, {3, 0, {}, {}}),
            std::vector<std::uint16_t>(6));
  EXPECT_TRUE(nvfp4_gemm({0, 1, {}, {}}, b).empty());
}

TEST(Nvfp4Gemm, RejectsMalformedOperands) {
  Nvfp4Matrix a{1, 1, std::vector<std::uint8_t>(8), {0x38}};
  auto b = a;
  EXPECT_THROW(nvfp4_gemm(a, b, {1, 0, 1}), std::invalid_argument);
  b.k = 2;
  EXPECT_THROW(nvfp4_gemm(a, b), std::invalid_argument);
  b = a;
  b.packed.pop_back();
  EXPECT_THROW(nvfp4_gemm(a, b), std::invalid_argument);
  b = a;
  b.block_scales.clear();
  EXPECT_THROW(nvfp4_gemm(a, b), std::invalid_argument);
  for (std::uint8_t code : {0x7f, 0x80, 0xb8}) {
    b.block_scales = {code};
    EXPECT_THROW(nvfp4_gemm(a, b), std::invalid_argument);
  }
  b.block_scales = {0x7e};
  for (float scale : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::max(), std::nanf("")}) {
    b.global_scale = scale;
    EXPECT_THROW(nvfp4_gemm(a, b), std::invalid_argument);
  }
  b = a;
  b.rows = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW(nvfp4_gemm(a, b), std::length_error);
}

TEST(Bf16Gemm, AccumulatesInFp32AcrossReductionTiles) {
  const std::vector<std::uint16_t> a{0x4380, 0x3f80, 0xc380};
  const std::vector<std::uint16_t> b{0x4380, 0x3f80, 0x4380};
  EXPECT_EQ(bf16_gemm(a, b, 1, 1, 3, {1, 1, 1}),
            (std::vector<std::uint16_t>{0x3f80}));
  EXPECT_THROW(bf16_gemm(a, b, 1, 2, 3), std::invalid_argument);
}

}  // namespace
