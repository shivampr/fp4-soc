#pragma once

#include <tlm_utils/multi_passthrough_target_socket.h>
#include <tlm_utils/simple_initiator_socket.h>
#include <tlm_utils/simple_target_socket.h>

#include <array>
#include <deque>
#include <memory>
#include <optional>
#include <systemc>
#include <tlm>
#include <vector>

#include "fp4soc/soc_plan.hpp"

namespace fp4soc {

namespace reg {
inline constexpr unsigned Id = 0x00, M = 0x04, N = 0x08, K = 0x0c;
inline constexpr unsigned A = 0x10, AScale = 0x14, B = 0x18, BScale = 0x1c;
inline constexpr unsigned C = 0x20, AGlobal = 0x24, BGlobal = 0x28;
inline constexpr unsigned Submit = 0x2c, Status = 0x30, CompletionId = 0x34;
inline constexpr unsigned CompletionStatus = 0x38, Ack = 0x3c, Reset = 0x40;
inline constexpr unsigned Busy = 1, QueueFull = 2, CompletionReady = 4;
}  // namespace reg

struct Completion {
  std::uint32_t id;
  CompletionStatus status;
};

struct SocCounters {
  std::uint64_t external_read_bytes = 0, external_write_bytes = 0;
  std::uint64_t scratch_read_bytes = 0, scratch_write_bytes = 0;
  std::uint64_t transactions = 0, rejected_transactions = 0;
  std::uint64_t tiles = 0, macs = 0, rejected_submissions = 0;
  std::uint64_t completed_commands = 0, failed_commands = 0;
  std::uint64_t dmi_hits = 0, dmi_grants = 0, dmi_invalidations = 0;
  sc_core::sc_time compute_time = sc_core::SC_ZERO_TIME;
  sc_core::sc_time dma_time = sc_core::SC_ZERO_TIME;
  sc_core::sc_time overlap_time = sc_core::SC_ZERO_TIME;
  sc_core::sc_time command_queue_wait = sc_core::SC_ZERO_TIME;
  sc_core::sc_time slot_wait = sc_core::SC_ZERO_TIME;
  sc_core::sc_time completion_wait = sc_core::SC_ZERO_TIME;

  void dma_activity(bool begin);
  void compute_activity(bool begin);

 private:
  void account_overlap();
  unsigned dma_active_ = 0;
  bool compute_active_ = false;
  sc_core::sc_time last_activity_ = sc_core::SC_ZERO_TIME;
};

struct TransactionRecord {
  int initiator;
  std::uint64_t address;
  unsigned length;
  tlm::tlm_command command;
  tlm::tlm_response_status response;
  sc_core::sc_time start, end;
  bool used_dmi = false;
};

enum class DmiAccess { Disabled, ReadOnly, ReadWrite };

class Memory : public sc_core::sc_module {
 public:
  tlm_utils::simple_target_socket<Memory> target{"target"};
  Memory(sc_core::sc_module_name name, std::uint64_t base, std::size_t capacity,
         double bytes_per_ns, double latency_ns, bool enable_dmi = false);

  // Invoke from a simulation thread. Changing grant permissions revokes
  // cached pointers; ordinary TLM reads/writes retain their permissions.
  void set_dmi_access(DmiAccess access);
  void invalidate_dmi();

 private:
  friend class Interconnect;
  void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);
  bool get_direct(tlm::tlm_generic_payload& tx, tlm::tlm_dmi& dmi);
  bool access(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay,
              const tlm::tlm_dmi* grant);
  bool can_grant(const tlm::tlm_generic_payload& tx) const;
  std::uint64_t base_;
  std::vector<unsigned char> bytes_;
  double bandwidth_, latency_;
  sc_core::sc_mutex port_;
  DmiAccess dmi_access_;
  std::uint64_t dmi_generation_ = 0;
};

class Control : public sc_core::sc_module {
 public:
  tlm_utils::simple_target_socket<Control> target{"target"};
  sc_core::sc_out<bool> irq{"irq"};
  Control(sc_core::sc_module_name name, const SocConfig& config,
          SocCounters& counters);
  GemmCommand take();
  void complete(Completion completion);

 private:
  void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);
  void update_irq();
  SocConfig config_;
  SocCounters& counters_;
  std::array<std::uint32_t, 11> registers_{};
  struct PendingCommand {
    GemmCommand command;
    sc_core::sc_time submitted;
  };
  std::deque<PendingCommand> commands_;
  std::deque<Completion> completions_;
  bool busy_ = false;
  sc_core::sc_event command_event_, space_event_, irq_event_;
};

class Interconnect : public sc_core::sc_module {
 public:
  tlm_utils::multi_passthrough_target_socket<Interconnect> target{"target"};
  tlm_utils::simple_initiator_socket<Interconnect> external{"external"};
  tlm_utils::simple_initiator_socket<Interconnect> scratch{"scratch"};
  tlm_utils::simple_initiator_socket<Interconnect> control{"control"};
  std::vector<TransactionRecord> trace;
  Interconnect(sc_core::sc_module_name name, const SocConfig& config,
               SocCounters& counters, Memory& external_memory,
               Memory& scratch_memory);

 private:
  void transport(int id, tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);
  SocConfig config_;
  SocCounters& counters_;
  bool memory_transport(
      tlm::tlm_generic_payload& tx, sc_core::sc_time& delay, Memory& memory,
      tlm_utils::simple_initiator_socket<Interconnect>& socket,
      std::optional<tlm::tlm_dmi>& cache);
  void invalidate_external(sc_dt::uint64 start, sc_dt::uint64 end);
  void invalidate_scratch(sc_dt::uint64 start, sc_dt::uint64 end);
  void invalidate(std::optional<tlm::tlm_dmi>& cache, sc_dt::uint64 start,
                  sc_dt::uint64 end);
  Memory& external_memory_;
  Memory& scratch_memory_;
  std::optional<tlm::tlm_dmi> external_cache_, scratch_cache_;
};

struct CommandState {
  GemmCommand descriptor;
  CompletionStatus status = CompletionStatus::Success;
  std::size_t finished = 0;
};

struct TileJob {
  std::shared_ptr<CommandState> command;
  std::size_t row, col;
  unsigned slot;
  TileLayout layout;
  CompletionStatus status = CompletionStatus::Success;
};
using Job = std::shared_ptr<TileJob>;

class Dma : public sc_core::sc_module {
 public:
  tlm_utils::simple_initiator_socket<Dma> initiator{"initiator"};
  sc_core::sc_fifo_out<Job> ready{"ready"};
  sc_core::sc_fifo_in<Job> computed{"computed"};
  Dma(sc_core::sc_module_name name, const SocConfig& config, Control& control,
      SocCounters& counters);

 private:
  void load_worker();
  void store_worker();
  bool copy(std::uint64_t from, std::uint64_t to, std::size_t bytes);
  SocConfig config_;
  Control& control_;
  SocCounters& counters_;
  sc_core::sc_fifo<unsigned> free_slots_;
  sc_core::sc_event finished_;
};

class TensorEngine : public sc_core::sc_module {
 public:
  tlm_utils::simple_initiator_socket<TensorEngine> initiator{"initiator"};
  sc_core::sc_fifo_in<Job> ready{"ready"};
  sc_core::sc_fifo_out<Job> computed{"computed"};
  TensorEngine(sc_core::sc_module_name name, const SocConfig& config,
               SocCounters& counters);

 private:
  void run();
  SocConfig config_;
  SocCounters& counters_;
};

class HostDriver : public sc_core::sc_module {
 public:
  tlm_utils::simple_initiator_socket<HostDriver> initiator{"initiator"};
  explicit HostDriver(sc_core::sc_module_name name) : sc_module(name) {}
  // Call from a SystemC thread. Addresses are in the physical bus map.
  bool write(std::uint64_t address, const std::vector<std::uint8_t>& bytes);
  bool read(std::uint64_t address, std::vector<std::uint8_t>& bytes);
  bool write_reg(unsigned address, std::uint32_t value);
  bool read_reg(unsigned address, std::uint32_t& value);
  bool submit(const GemmCommand& command);
  bool pop_completion(Completion& completion);
};

class Soc : public sc_core::sc_module {
 public:
  const SocConfig config;
  SocCounters counters;
  sc_core::sc_signal<bool> irq{"irq"};
  HostDriver host;
  Control control;
  Memory external, scratch;
  Interconnect bus;
  Dma dma;
  TensorEngine tensor;
  Soc(sc_core::sc_module_name name, SocConfig config = {});

 private:
  sc_core::sc_fifo<Job> ready_, computed_;
};

}  // namespace fp4soc
