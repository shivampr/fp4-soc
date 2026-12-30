#include <algorithm>
#include <exception>
#include <iostream>
#include <stdexcept>

#include "fp4soc/soc.hpp"
#include "gemm_protocol.hpp"

namespace {
using namespace fp4soc;
using namespace sc_core;

SocConfig configure(const probe::Input& input, bool dmi) {
  if (!input.m || !input.n || !input.k || input.m > UINT32_MAX ||
      input.n > UINT32_MAX || input.k > UINT32_MAX) {
    throw std::invalid_argument("invalid SoC dimensions");
  }
  const auto full = tile_layout(input.m, input.n, input.k);
  const auto tile = tile_layout(std::min(input.m, input.tile.m),
                                std::min(input.n, input.tile.n), input.k);
  if (full.bytes > kAddressWindow || tile.bytes > kAddressWindow / 2) {
    throw std::invalid_argument("case exceeds SoC address map");
  }
  if (input.a.packed.size() != full.a_scales ||
      input.a.block_scales.size() != full.b - full.a_scales ||
      input.b.packed.size() != full.b_scales - full.b ||
      input.b.block_scales.size() != full.c - full.b_scales) {
    throw std::invalid_argument("operand buffer size does not match shape");
  }
  SocConfig config;
  config.external_bytes = full.bytes;
  config.scratch_bytes = 2 * tile.bytes;
  config.tile = input.tile;
  config.enable_dmi = dmi;
  return config;
}

class Replay : public sc_module {
 public:
  Soc soc;
  bool success = false;
  Replay(sc_module_name name, const probe::Input& input, bool dmi)
      : sc_module(name), soc("soc", configure(input, dmi)), input_(input) {
    SC_THREAD(run);
  }

 private:
  const probe::Input& input_;

  void run() {
    const auto l = tile_layout(input_.m, input_.n, input_.k);
    const auto base = kExternalBase;
    const GemmCommand command{1,
                              static_cast<std::uint32_t>(input_.m),
                              static_cast<std::uint32_t>(input_.n),
                              static_cast<std::uint32_t>(input_.k),
                              base + l.a,
                              base + l.a_scales,
                              base + l.b,
                              base + l.b_scales,
                              base + l.c,
                              input_.a.global_scale,
                              input_.b.global_scale};
    if (!soc.host.write(command.a, input_.a.packed) ||
        !soc.host.write(command.a_scales, input_.a.block_scales) ||
        !soc.host.write(command.b, input_.b.packed) ||
        !soc.host.write(command.b_scales, input_.b.block_scales) ||
        !soc.host.submit(command))
      return;
    while (!soc.irq.read()) wait(soc.irq.posedge_event());
    Completion completion{};
    if (!soc.host.pop_completion(completion) || completion.id != command.id ||
        completion.status != CompletionStatus::Success)
      return;
    std::vector<std::uint8_t> output(l.bytes - l.c);
    if (!soc.host.read(command.c, output)) return;
    for (std::size_t i = 0; i < output.size(); i += 2) {
      std::cout << (unsigned(output[i]) | (unsigned(output[i + 1]) << 8))
                << '\n';
    }
    success = true;
  }
};
}  // namespace

int sc_main(int argc, char** argv) {
  try {
    const bool dmi = argc == 2 && std::string(argv[1]) == "--dmi";
    if (argc != 1 && !dmi)
      throw std::invalid_argument("usage: fp4_soc_probe [--dmi]");
    const auto input = probe::read(std::cin);
    Replay replay("replay", input, dmi);
    sc_start();
    if (!replay.success)
      throw std::runtime_error("SoC command failed or stalled");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
