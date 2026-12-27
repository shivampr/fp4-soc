#include "fp4soc/soc.hpp"

#include <gtest/gtest.h>

#include <iostream>

#include "fp4soc/gemm.hpp"

namespace {
using namespace fp4soc;
using namespace sc_core;

SocConfig config(bool overlap) {
  SocConfig c;
  c.external_bytes = 4096;
  c.scratch_bytes = 512;
  c.tile = {2, 2, 5};
  c.command_depth = 1;
  c.completion_depth = 1;
  c.macs_per_ns = 0.5;
  c.double_buffer = overlap;
  c.trace_transactions = true;
  return c;
}

class Workload : public sc_module {
 public:
  Soc soc;
  bool done = false;
  sc_time elapsed = SC_ZERO_TIME;
  sc_time first_overlap = SC_ZERO_TIME;
  sc_time first_compute = SC_ZERO_TIME;
  sc_time first_dma = SC_ZERO_TIME;
  Workload(sc_module_name name, bool overlap, bool extended)
      : sc_module(name), soc("soc", config(overlap)), extended_(extended) {
    SC_THREAD(run);
  }

 private:
  bool extended_;

  Completion receive() {
    Completion c{};
    std::uint32_t status;
    do {
      if (!soc.host.read_reg(reg::Status, status)) {
        ADD_FAILURE() << "status read failed";
        return c;
      }
      if (!(status & reg::CompletionReady)) wait(sc_time(1, SC_NS));
    } while (!(status & reg::CompletionReady));
    wait(SC_ZERO_TIME);
    wait(SC_ZERO_TIME);
    EXPECT_TRUE(soc.irq.read());
    EXPECT_TRUE(soc.host.pop_completion(c));
    wait(SC_ZERO_TIME);
    wait(SC_ZERO_TIME);
    return c;
  }

  void run() {
    const auto base = kExternalBase;
    Nvfp4Matrix a{4, 17, std::vector<std::uint8_t>(64, 0x22),
                  std::vector<std::uint8_t>(8, 0x38), 0.5F};
    Nvfp4Matrix b{5, 17, std::vector<std::uint8_t>(80, 0x33),
                  std::vector<std::uint8_t>(10, 0x40), 2.0F};
    // Vary the rows and poison the tail of the final block.
    a.packed[16] = 0x0a;
    b.packed[8] = 0xf3;
    b.block_scales[3] = 0x30;
    const auto golden = nvfp4_gemm(a, b);
    GemmCommand d{11,
                  4,
                  5,
                  17,
                  base,
                  base + 80,
                  base + 96,
                  base + 192,
                  base + 256,
                  a.global_scale,
                  b.global_scale};
    EXPECT_TRUE(soc.host.write(d.a, a.packed));
    EXPECT_TRUE(soc.host.write(d.a_scales, a.block_scales));
    EXPECT_TRUE(soc.host.write(d.b, b.packed));
    EXPECT_TRUE(soc.host.write(d.b_scales, b.block_scales));
    const auto start = sc_time_stamp();
    EXPECT_TRUE(soc.host.submit(d));
    auto completion = receive();
    elapsed = sc_time_stamp() - start;
    first_overlap = soc.counters.overlap_time;
    first_compute = soc.counters.compute_time;
    first_dma = soc.counters.dma_time;
    EXPECT_EQ(completion.id, 11u);
    EXPECT_EQ(completion.status, CompletionStatus::Success);
    EXPECT_FALSE(soc.irq.read());
    std::vector<std::uint8_t> output(golden.size() * 2);
    EXPECT_TRUE(soc.host.read(d.c, output));
    for (std::size_t i = 0; i < golden.size(); ++i) {
      EXPECT_EQ(static_cast<unsigned>(output[2 * i]) |
                    (static_cast<unsigned>(output[2 * i + 1]) << 8),
                golden[i]);
    }
    EXPECT_EQ(soc.counters.macs, 4u * 5 * 17);
    EXPECT_EQ(soc.counters.tiles, 6u);
    EXPECT_EQ(soc.counters.scratch_write_bytes,
              soc.counters.scratch_read_bytes);
    EXPECT_EQ(soc.bus.trace.size(), soc.counters.transactions);
    for (const auto& record : soc.bus.trace)
      EXPECT_GE(record.end, record.start);

    if (extended_) {
      EXPECT_FALSE(
          soc.host.write(base + soc.config.external_bytes - 1, {1, 2}));
      EXPECT_FALSE(
          soc.host.write(kScratchBase + soc.config.scratch_bytes, {1}));
      EXPECT_FALSE(soc.host.write(0x40000000, {1}));
      EXPECT_FALSE(soc.host.write_reg(3, 1));
      d.id = 12;
      EXPECT_TRUE(soc.host.submit(d));
      wait(sc_time(1, SC_NS));
      EXPECT_FALSE(soc.host.write_reg(reg::Reset, 1));
      d.id = 13;
      EXPECT_TRUE(soc.host.submit(d));
      d.id = 14;
      EXPECT_FALSE(soc.host.submit(d));
      EXPECT_EQ(soc.counters.rejected_submissions, 1u);
      // Leave the first completion unacknowledged while the second finishes.
      wait(sc_time(10, SC_US));
      EXPECT_TRUE(soc.irq.read());
      std::uint32_t status = 0;
      EXPECT_TRUE(soc.host.read_reg(reg::Status, status));
      EXPECT_TRUE(status & reg::Busy);
      EXPECT_EQ(receive().id, 12u);
      EXPECT_EQ(receive().id, 13u);
      EXPECT_FALSE(soc.irq.read());
      EXPECT_GT(soc.counters.completion_wait, SC_ZERO_TIME);
      std::vector<std::uint8_t> repeated(output.size());
      EXPECT_TRUE(soc.host.read(d.c, repeated));
      EXPECT_EQ(repeated, output);
      d.id = 15;
      d.c = base + soc.config.external_bytes - 1;
      EXPECT_TRUE(soc.host.submit(d));
      EXPECT_EQ(receive().status, CompletionStatus::InvalidDescriptor);
      d.id = 16;
      d.c = base + 256;
      EXPECT_TRUE(soc.host.write(d.a_scales, {0x7f}));
      EXPECT_TRUE(soc.host.submit(d));
      EXPECT_EQ(receive().status, CompletionStatus::NumericalError);
      EXPECT_TRUE(soc.host.write_reg(reg::Reset, 1));
      EXPECT_TRUE(soc.host.read_reg(reg::Status, status));
      EXPECT_EQ(status, 0u);
      EXPECT_TRUE(soc.host.read_reg(reg::Id, status));
      EXPECT_EQ(status, 0u);
    }
    done = true;
  }
};

TEST(SocIntegration, TiledDmaInterruptsAndBackpressure) {
  Workload sequential("sequential", false, false);
  Workload overlapped("overlapped", true, true);
  sc_start(sc_time(100, SC_US));
  EXPECT_TRUE(sequential.done);
  EXPECT_TRUE(overlapped.done);
  EXPECT_LT(overlapped.elapsed, sequential.elapsed);
  EXPECT_EQ(sequential.first_overlap, SC_ZERO_TIME);
  EXPECT_GT(overlapped.first_overlap, SC_ZERO_TIME);
  EXPECT_EQ(overlapped.soc.counters.completed_commands, 5u);
  EXPECT_EQ(overlapped.soc.counters.failed_commands, 2u);
  std::cout << "Modeled first command (4x5x17, 340 MACs, 6 tiles)\n";
  for (const auto* workload : {&sequential, &overlapped}) {
    std::cout << workload->name() << ": elapsed=" << workload->elapsed
              << ", compute=" << workload->first_compute
              << ", DMA copy time=" << workload->first_dma
              << ", DMA/compute overlap=" << workload->first_overlap << '\n';
  }
}
}  // namespace

int sc_main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
