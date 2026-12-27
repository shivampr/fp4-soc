#include "fp4soc/soc_plan.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

using namespace fp4soc;

TEST(SocPlan, LayoutAndPadding) {
  const auto l = tile_layout(2, 3, 17);
  EXPECT_EQ(l.row_bytes, 16);
  EXPECT_EQ(l.scale_row_bytes, 2);
  EXPECT_EQ(l.a_scales, 32);
  EXPECT_EQ(l.b, 36);
  EXPECT_EQ(l.b_scales, 84);
  EXPECT_EQ(l.c, 90);
  EXPECT_EQ(l.bytes, 102);
  EXPECT_THROW(tile_layout(std::numeric_limits<std::size_t>::max(), 2, 17),
               std::length_error);
}

TEST(SocPlan, RangeChecksAvoidWraparound) {
  EXPECT_TRUE(contains_range(100, 16, 115, 1));
  EXPECT_FALSE(contains_range(100, 16, 115, 2));
  EXPECT_FALSE(contains_range(100, 16, 99, 1));
  EXPECT_FALSE(contains_range(100, 16, UINT64_MAX, 1));
}

TEST(SocPlan, ValidatesDescriptorAndScratchCapacity) {
  SocConfig c;
  GemmCommand d{7,
                2,
                3,
                17,
                kExternalBase,
                kExternalBase + 32,
                kExternalBase + 36,
                kExternalBase + 84,
                kExternalBase + 90};
  c.scratch_bytes = 204;
  EXPECT_TRUE(valid_command(c, d));
  c.scratch_bytes = 203;
  EXPECT_FALSE(valid_command(c, d));
  c.double_buffer = false;
  EXPECT_TRUE(valid_command(c, d));
  d.c = d.a;
  EXPECT_FALSE(valid_command(c, d));
  d.c = kExternalBase + c.external_bytes - 11;
  EXPECT_FALSE(valid_command(c, d));
  d.c = kExternalBase + 90;
  d.k = UINT32_MAX;
  EXPECT_FALSE(valid_command(c, d));
  c.tile.k = 0;
  EXPECT_THROW(validate_config(c), std::invalid_argument);
}
