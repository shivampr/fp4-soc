#include "fp4soc/soc_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fp4soc {
namespace {

std::size_t multiply(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::length_error("size overflow");
  }
  return a * b;
}

std::size_t add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::length_error("size overflow");
  }
  return a + b;
}

bool overlap(std::uint64_t a, std::size_t al, std::uint64_t b, std::size_t bl) {
  return al && bl && a < b + bl && b < a + al;
}

}  // namespace

void validate_config(const SocConfig& c) {
  if (!c.external_bytes || c.external_bytes > kAddressWindow ||
      c.scratch_bytes < 2 || c.scratch_bytes > kAddressWindow ||
      !c.command_depth || !c.completion_depth || !c.tile.m || !c.tile.n ||
      !c.tile.k || c.command_depth > std::numeric_limits<int>::max() ||
      c.completion_depth > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("invalid SoC capacity, queue depth or tile");
  }
  for (double rate :
       {c.external_bytes_per_ns, c.scratch_bytes_per_ns, c.macs_per_ns}) {
    if (!std::isfinite(rate) || rate <= 0) {
      throw std::invalid_argument("invalid SoC throughput");
    }
  }
  for (double latency :
       {c.external_latency_ns, c.scratch_latency_ns, c.mmio_latency_ns}) {
    if (!std::isfinite(latency) || latency < 0) {
      throw std::invalid_argument("invalid SoC latency");
    }
  }
}

bool contains_range(std::uint64_t base, std::size_t capacity,
                    std::uint64_t address, std::size_t length) {
  if (address < base || address - base > capacity) return false;
  return length <= capacity - (address - base);
}

TileLayout tile_layout(std::size_t m, std::size_t n, std::size_t k) {
  const auto blocks = k / 16 + (k % 16 != 0);
  const auto row_bytes = multiply(blocks, 8);
  TileLayout l{m, n, row_bytes, blocks, 0, 0, 0, 0, 0, 0};
  l.a_scales = multiply(m, row_bytes);
  l.b = add(l.a_scales, multiply(m, blocks));
  l.b_scales = add(l.b, multiply(n, row_bytes));
  l.c = add(l.b_scales, multiply(n, blocks));
  l.bytes = add(l.c, multiply(multiply(m, n), 2));
  return l;
}

bool valid_command(const SocConfig& c, const GemmCommand& d) {
  if (!d.m || !d.n || !d.k || !std::isfinite(d.a_global) ||
      !std::isfinite(d.b_global) || d.a_global <= 0 || d.b_global <= 0)
    return false;
  try {
    const auto full = tile_layout(d.m, d.n, d.k);
    const auto tile = tile_layout(std::min<std::size_t>(d.m, c.tile.m),
                                  std::min<std::size_t>(d.n, c.tile.n), d.k);
    if (tile.bytes > c.scratch_bytes / (c.double_buffer ? 2 : 1)) return false;
    const std::size_t output = full.bytes - full.c;
    if (!contains_range(kExternalBase, c.external_bytes, d.c, output))
      return false;
    const std::uint64_t addresses[] = {d.a, d.a_scales, d.b, d.b_scales};
    const std::size_t sizes[] = {full.a_scales, full.b - full.a_scales,
                                 full.b_scales - full.b,
                                 full.c - full.b_scales};
    for (int i = 0; i < 4; ++i) {
      if (!contains_range(kExternalBase, c.external_bytes, addresses[i],
                          sizes[i]) ||
          overlap(d.c, output, addresses[i], sizes[i]))
        return false;
    }
    return true;
  } catch (const std::length_error&) {
    return false;
  }
}

}  // namespace fp4soc
