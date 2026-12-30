#pragma once

#include <cstddef>
#include <cstdint>

#include "fp4soc/gemm.hpp"

namespace fp4soc {

inline constexpr std::uint64_t kExternalBase = 0x10000000;
inline constexpr std::uint64_t kScratchBase = 0x20000000;
inline constexpr std::uint64_t kAddressWindow = 0x10000000;

struct SocConfig {
  std::size_t external_bytes = 1 << 20;
  std::size_t scratch_bytes = 1 << 16;
  std::size_t command_depth = 2;
  std::size_t completion_depth = 2;
  GemmTile tile{};
  double external_bytes_per_ns = 16;
  double scratch_bytes_per_ns = 64;
  double external_latency_ns = 20;
  double scratch_latency_ns = 1;
  double mmio_latency_ns = 1;
  double macs_per_ns = 64;
  bool double_buffer = true;
  bool trace_transactions = false;
  bool enable_dmi = false;
};

struct GemmCommand {
  std::uint32_t id = 0, m = 0, n = 0, k = 0;
  std::uint64_t a = 0, a_scales = 0, b = 0, b_scales = 0, c = 0;
  float a_global = 1, b_global = 1;
};

enum class CompletionStatus : std::uint32_t {
  Success = 0,
  InvalidDescriptor = 1,
  TransportError = 2,
  NumericalError = 3,
};

struct TileLayout {
  std::size_t m, n, row_bytes, scale_row_bytes;
  std::size_t a, a_scales, b, b_scales, c, bytes;
};

void validate_config(const SocConfig& config);
bool contains_range(std::uint64_t base, std::size_t capacity,
                    std::uint64_t address, std::size_t length);
TileLayout tile_layout(std::size_t m, std::size_t n, std::size_t k);
bool valid_command(const SocConfig& config, const GemmCommand& command);

}  // namespace fp4soc
