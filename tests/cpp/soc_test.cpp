#include "fp4soc/soc.hpp"

#include <gtest/gtest.h>

#include <iostream>

#include "fp4soc/gemm.hpp"

namespace {
using namespace fp4soc;
using namespace sc_core;

SocConfig config(bool overlap, bool dmi = false) {
  SocConfig c;
  c.external_bytes = 4096;
  c.scratch_bytes = 512;
  c.tile = {2, 2, 5};
  c.command_depth = 1;
  c.completion_depth = 1;
  c.macs_per_ns = 0.5;
  c.double_buffer = overlap;
  c.trace_transactions = true;
  c.enable_dmi = dmi;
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
  Workload(sc_module_name name, bool overlap, bool extended, bool dmi = false)
      : sc_module(name), soc("soc", config(overlap, dmi)), extended_(extended) {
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

class DmiChecks : public sc_module {
 public:
  Soc soc;
  bool done = false;
  DmiChecks(sc_module_name name)
      : sc_module(name), soc("soc", config(true, true)) {
    SC_THREAD(run);
    SC_THREAD(revoke_in_flight);
  }

 private:
  sc_event revoke_;

  void revoke_in_flight() {
    wait(revoke_);
    wait(sc_time(5, SC_NS));
    soc.external.invalidate_dmi();
  }

  void run() {
    const auto address = kExternalBase + 128;
    std::vector<std::uint8_t> data(4);
    EXPECT_TRUE(soc.host.write(address, {1, 2, 3, 4}));
    EXPECT_TRUE(soc.host.read(address, data));
    EXPECT_EQ(data, (std::vector<std::uint8_t>{1, 2, 3, 4}));
    EXPECT_TRUE(soc.bus.trace.back().used_dmi);
    revoke_.notify(SC_ZERO_TIME);
    EXPECT_TRUE(soc.host.write(address, {4, 3, 2, 1}));
    EXPECT_FALSE(soc.bus.trace.back().used_dmi);
    EXPECT_EQ(soc.counters.dmi_invalidations, 1u);
    EXPECT_TRUE(soc.host.read(address, data));
    EXPECT_TRUE(soc.bus.trace.back().used_dmi);
    EXPECT_EQ(data, (std::vector<std::uint8_t>{4, 3, 2, 1}));
    soc.external.set_dmi_access(DmiAccess::ReadOnly);
    EXPECT_TRUE(soc.host.read(address, data));
    EXPECT_FALSE(soc.bus.trace.back().used_dmi);
    EXPECT_TRUE(soc.host.write(address, {9, 8, 7, 6}));
    EXPECT_FALSE(soc.bus.trace.back().used_dmi);
    EXPECT_TRUE(soc.host.read(address, data));
    EXPECT_TRUE(soc.bus.trace.back().used_dmi);
    EXPECT_EQ(data, (std::vector<std::uint8_t>{9, 8, 7, 6}));
    EXPECT_FALSE(
        soc.host.read(kExternalBase + soc.config.external_bytes - 2, data));
    EXPECT_FALSE(soc.bus.trace.back().used_dmi);
    // A malformed transaction inside a cached region must still fail.
    tlm::tlm_generic_payload tx;
    tx.set_command(tlm::TLM_READ_COMMAND);
    tx.set_address(address);
    tx.set_data_ptr(data.data());
    tx.set_data_length(4);
    tx.set_streaming_width(2);
    sc_time delay = SC_ZERO_TIME;
    soc.host.initiator->b_transport(tx, delay);
    EXPECT_EQ(tx.get_response_status(), tlm::TLM_BURST_ERROR_RESPONSE);
    EXPECT_FALSE(soc.bus.trace.back().used_dmi);
    unsigned char byte_enable = 0xff;
    tx.set_streaming_width(4);
    tx.set_byte_enable_ptr(&byte_enable);
    tx.set_byte_enable_length(1);
    soc.host.initiator->b_transport(tx, delay);
    EXPECT_EQ(tx.get_response_status(), tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
    EXPECT_FALSE(soc.bus.trace.back().used_dmi);
    soc.external.set_dmi_access(DmiAccess::Disabled);
    EXPECT_TRUE(soc.host.read(address, data));
    EXPECT_FALSE(soc.bus.trace.back().used_dmi);
    EXPECT_EQ(soc.counters.dmi_invalidations, 3u);
    EXPECT_EQ(soc.counters.dmi_hits, 3u);
    done = true;
  }
};

void compare(const Workload& baseline, const Workload& dmi) {
  const auto& a = baseline.soc.counters;
  const auto& b = dmi.soc.counters;
  EXPECT_EQ(baseline.elapsed, dmi.elapsed);
  EXPECT_EQ(a.external_read_bytes, b.external_read_bytes);
  EXPECT_EQ(a.external_write_bytes, b.external_write_bytes);
  EXPECT_EQ(a.scratch_read_bytes, b.scratch_read_bytes);
  EXPECT_EQ(a.scratch_write_bytes, b.scratch_write_bytes);
  EXPECT_EQ(a.transactions, b.transactions);
  EXPECT_EQ(a.rejected_transactions, b.rejected_transactions);
  EXPECT_EQ(a.macs, b.macs);
  EXPECT_EQ(a.tiles, b.tiles);
  EXPECT_EQ(a.completed_commands, b.completed_commands);
  EXPECT_EQ(a.failed_commands, b.failed_commands);
  EXPECT_EQ(a.rejected_submissions, b.rejected_submissions);
  EXPECT_EQ(a.compute_time, b.compute_time);
  EXPECT_EQ(a.dma_time, b.dma_time);
  EXPECT_EQ(a.overlap_time, b.overlap_time);
  EXPECT_EQ(a.command_queue_wait, b.command_queue_wait);
  EXPECT_EQ(a.slot_wait, b.slot_wait);
  EXPECT_EQ(a.completion_wait, b.completion_wait);
  EXPECT_EQ(a.dmi_hits, 0u);
  EXPECT_GT(b.dmi_hits, 0u);
  EXPECT_EQ(b.dmi_grants, 2u);
  const auto& x = baseline.soc.bus.trace;
  const auto& y = dmi.soc.bus.trace;
  ASSERT_EQ(x.size(), y.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    EXPECT_EQ(x[i].initiator, y[i].initiator);
    EXPECT_EQ(x[i].address, y[i].address);
    EXPECT_EQ(x[i].length, y[i].length);
    EXPECT_EQ(x[i].command, y[i].command);
    EXPECT_EQ(x[i].response, y[i].response);
    EXPECT_EQ(x[i].start, y[i].start);
    EXPECT_EQ(x[i].end, y[i].end);
  }
}

TEST(SocIntegration, TiledDmaInterruptsAndBackpressure) {
  Workload sequential("sequential", false, false);
  Workload overlapped("overlapped", true, true);
  Workload direct("direct", true, true, true);
  DmiChecks checks("dmi_checks");
  sc_start(sc_time(100, SC_US));
  EXPECT_TRUE(sequential.done);
  EXPECT_TRUE(overlapped.done);
  EXPECT_TRUE(direct.done);
  EXPECT_TRUE(checks.done);
  compare(overlapped, direct);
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
