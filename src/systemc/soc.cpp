#include "fp4soc/soc.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace fp4soc {
namespace {

using namespace sc_core;
using namespace tlm;

void consume(sc_time& delay) {
  if (delay != SC_ZERO_TIME) wait(delay);
  delay = SC_ZERO_TIME;
}

bool valid_payload(tlm_generic_payload& tx) {
  tx.set_dmi_allowed(false);
  if (!tx.is_read() && !tx.is_write()) {
    tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE);
    return false;
  }
  if (tx.get_byte_enable_ptr()) {
    tx.set_response_status(TLM_BYTE_ENABLE_ERROR_RESPONSE);
    return false;
  }
  if (!tx.get_data_ptr() || !tx.get_data_length() ||
      tx.get_streaming_width() < tx.get_data_length()) {
    tx.set_response_status(TLM_BURST_ERROR_RESPONSE);
    return false;
  }
  return true;
}

template <typename Socket>
bool transfer(Socket& socket, tlm_command command, std::uint64_t address,
              std::vector<std::uint8_t>& bytes) {
  if (bytes.empty()) return true;
  if (bytes.size() > std::numeric_limits<unsigned>::max()) return false;
  tlm_generic_payload tx;
  tx.set_command(command);
  tx.set_address(address);
  tx.set_data_ptr(bytes.data());
  tx.set_data_length(static_cast<unsigned>(bytes.size()));
  tx.set_streaming_width(tx.get_data_length());
  tx.set_response_status(TLM_INCOMPLETE_RESPONSE);
  sc_time delay = SC_ZERO_TIME;
  socket->b_transport(tx, delay);
  consume(delay);
  return tx.is_response_ok();
}

std::uint32_t load32(const unsigned char* bytes) {
  std::uint32_t value = 0;
  for (unsigned i = 0; i < 4; ++i) value |= std::uint32_t(bytes[i]) << (8 * i);
  return value;
}

void store32(unsigned char* bytes, std::uint32_t value) {
  for (unsigned i = 0; i < 4; ++i)
    bytes[i] = static_cast<unsigned char>(value >> (8 * i));
}

float as_float(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint32_t as_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

std::uint64_t slot_address(const SocConfig& config, unsigned slot) {
  return kScratchBase +
         slot * (config.scratch_bytes / (config.double_buffer ? 2 : 1));
}

SocConfig checked_config(SocConfig config) {
  validate_config(config);
  return config;
}

bool covers(const tlm_dmi& grant, const tlm_generic_payload& tx) {
  const auto address = tx.get_address();
  return grant.get_dmi_ptr() && tx.get_data_length() &&
         address >= grant.get_start_address() &&
         address <= grant.get_end_address() &&
         tx.get_data_length() - 1 <= grant.get_end_address() - address &&
         ((tx.is_read() && grant.is_read_allowed()) ||
          (tx.is_write() && grant.is_write_allowed()));
}

}  // namespace

void SocCounters::account_overlap() {
  const auto now = sc_time_stamp();
  if (dma_active_ && compute_active_) overlap_time += now - last_activity_;
  last_activity_ = now;
}

void SocCounters::dma_activity(bool begin) {
  account_overlap();
  if (begin) {
    ++dma_active_;
  } else {
    --dma_active_;
  }
}

void SocCounters::compute_activity(bool begin) {
  account_overlap();
  compute_active_ = begin;
}

Memory::Memory(sc_module_name name, std::uint64_t base, std::size_t capacity,
               double bytes_per_ns, double latency_ns, bool enable_dmi)
    : sc_module(name),
      base_(base),
      bytes_(capacity),
      bandwidth_(bytes_per_ns),
      latency_(latency_ns),
      port_("port"),
      dmi_access_(enable_dmi ? DmiAccess::ReadWrite : DmiAccess::Disabled) {
  target.register_b_transport(this, &Memory::transport);
  target.register_get_direct_mem_ptr(this, &Memory::get_direct);
}

void Memory::transport(tlm_generic_payload& tx, sc_time& delay) {
  access(tx, delay, nullptr);
}

bool Memory::can_grant(const tlm_generic_payload& tx) const {
  return dmi_access_ != DmiAccess::Disabled &&
         (tx.is_read() ||
          (tx.is_write() && dmi_access_ == DmiAccess::ReadWrite));
}

bool Memory::get_direct(tlm_generic_payload& tx, tlm_dmi& dmi) {
  if (!contains_range(base_, bytes_.size(), tx.get_address(), 1) ||
      !can_grant(tx))
    return false;
  dmi.set_start_address(base_);
  dmi.set_end_address(base_ + bytes_.size() - 1);
  dmi.set_dmi_ptr(bytes_.data());
  if (dmi_access_ == DmiAccess::ReadWrite)
    dmi.allow_read_write();
  else
    dmi.allow_read();
  // Per-byte annotation. The shared memory service models the fixed latency
  // and rounds the complete transfer once, just like b_transport.
  dmi.set_read_latency(sc_time(1 / bandwidth_, SC_NS));
  dmi.set_write_latency(sc_time(1 / bandwidth_, SC_NS));
  return true;
}

void Memory::invalidate_dmi() {
  ++dmi_generation_;
  target->invalidate_direct_mem_ptr(base_, base_ + bytes_.size() - 1);
}

void Memory::set_dmi_access(DmiAccess access) {
  if (dmi_access_ == access) return;
  dmi_access_ = access;
  invalidate_dmi();
}

bool Memory::access(tlm_generic_payload& tx, sc_time& delay,
                    const tlm_dmi* grant) {
  consume(delay);
  if (!valid_payload(tx)) return false;
  if (!contains_range(base_, bytes_.size(), tx.get_address(),
                      tx.get_data_length())) {
    tx.set_response_status(TLM_ADDRESS_ERROR_RESPONSE);
    return false;
  }
  const auto generation = dmi_generation_;
  port_.lock();
  wait(sc_time(latency_ + tx.get_data_length() / bandwidth_, SC_NS));
  // A grant can be revoked while this process waits for the port or service.
  // Recheck before dereferencing the cached pointer. The accepted transaction
  // still finishes via the ordinary memory path if revoked in flight.
  const bool direct = grant && generation == dmi_generation_ && can_grant(tx) &&
                      covers(*grant, tx) &&
                      grant->get_dmi_ptr() == bytes_.data() &&
                      grant->get_start_address() == base_;
  auto* memory = direct ? grant->get_dmi_ptr() +
                              (tx.get_address() - grant->get_start_address())
                        : bytes_.data() + (tx.get_address() - base_);
  if (tx.is_read()) {
    std::memcpy(tx.get_data_ptr(), memory, tx.get_data_length());
  } else {
    std::memcpy(memory, tx.get_data_ptr(), tx.get_data_length());
  }
  tx.set_response_status(TLM_OK_RESPONSE);
  tx.set_dmi_allowed(can_grant(tx));
  port_.unlock();
  return direct;
}

Control::Control(sc_module_name name, const SocConfig& config,
                 SocCounters& counters)
    : sc_module(name), config_(config), counters_(counters) {
  target.register_b_transport(this, &Control::transport);
  SC_METHOD(update_irq);
  sensitive << irq_event_;
}

void Control::update_irq() { irq.write(!completions_.empty()); }

GemmCommand Control::take() {
  while (commands_.empty()) wait(command_event_);
  const auto command = commands_.front();
  commands_.pop_front();
  busy_ = true;
  counters_.command_queue_wait += sc_time_stamp() - command.submitted;
  return command.command;
}

void Control::complete(Completion completion) {
  const auto start = sc_time_stamp();
  while (completions_.size() >= config_.completion_depth) wait(space_event_);
  completions_.push_back(completion);
  counters_.completion_wait += sc_time_stamp() - start;
  ++counters_.completed_commands;
  if (completion.status != CompletionStatus::Success)
    ++counters_.failed_commands;
  busy_ = false;
  irq_event_.notify(SC_ZERO_TIME);
}

void Control::transport(tlm_generic_payload& tx, sc_time& delay) {
  consume(delay);
  if (!valid_payload(tx)) return;
  const auto address = tx.get_address();
  if (address % 4 || address > reg::Reset || tx.get_data_length() != 4) {
    tx.set_response_status(TLM_ADDRESS_ERROR_RESPONSE);
    return;
  }
  wait(sc_time(config_.mmio_latency_ns, SC_NS));
  tx.set_response_status(TLM_OK_RESPONSE);
  if (tx.is_read()) {
    std::uint32_t value = 0;
    if (address <= reg::BGlobal) {
      value = registers_[address / 4];
    } else if (address == reg::Status) {
      value = (busy_ ? reg::Busy : 0) |
              (commands_.size() >= config_.command_depth ? reg::QueueFull : 0) |
              (!completions_.empty() ? reg::CompletionReady : 0);
    } else if (!completions_.empty() && address == reg::CompletionId) {
      value = completions_.front().id;
    } else if (!completions_.empty() && address == reg::CompletionStatus) {
      value = static_cast<std::uint32_t>(completions_.front().status);
    } else {
      tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE);
      return;
    }
    store32(tx.get_data_ptr(), value);
    return;
  }
  const auto value = load32(tx.get_data_ptr());
  if (address <= reg::BGlobal) {
    registers_[address / 4] = value;
  } else if (value != 1) {
    tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE);
  } else if (address == reg::Submit) {
    if (commands_.size() >= config_.command_depth) {
      ++counters_.rejected_submissions;
      tx.set_response_status(TLM_GENERIC_ERROR_RESPONSE);
      return;
    }
    const auto& r = registers_;
    commands_.push_back({{r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                          as_float(r[9]), as_float(r[10])},
                         sc_time_stamp()});
    command_event_.notify(SC_ZERO_TIME);
  } else if (address == reg::Ack && !completions_.empty()) {
    completions_.pop_front();
    space_event_.notify(SC_ZERO_TIME);
    irq_event_.notify(SC_ZERO_TIME);
  } else if (address == reg::Reset && !busy_ && commands_.empty()) {
    registers_.fill(0);
    completions_.clear();
    space_event_.notify(SC_ZERO_TIME);
    irq_event_.notify(SC_ZERO_TIME);
  } else {
    tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE);
  }
}

Interconnect::Interconnect(sc_module_name name, const SocConfig& config,
                           SocCounters& counters, Memory& external_memory,
                           Memory& scratch_memory)
    : sc_module(name),
      config_(config),
      counters_(counters),
      external_memory_(external_memory),
      scratch_memory_(scratch_memory) {
  target.register_b_transport(this, &Interconnect::transport);
  external.register_invalidate_direct_mem_ptr(
      this, &Interconnect::invalidate_external);
  scratch.register_invalidate_direct_mem_ptr(this,
                                             &Interconnect::invalidate_scratch);
}

void Interconnect::invalidate(std::optional<tlm_dmi>& cache,
                              sc_dt::uint64 start, sc_dt::uint64 end) {
  if (cache && start <= cache->get_end_address() &&
      end >= cache->get_start_address()) {
    cache.reset();
    ++counters_.dmi_invalidations;
  }
}

void Interconnect::invalidate_external(sc_dt::uint64 start, sc_dt::uint64 end) {
  invalidate(external_cache_, start, end);
}

void Interconnect::invalidate_scratch(sc_dt::uint64 start, sc_dt::uint64 end) {
  invalidate(scratch_cache_, start, end);
}

bool Interconnect::memory_transport(
    tlm_generic_payload& tx, sc_time& delay, Memory& memory,
    tlm_utils::simple_initiator_socket<Interconnect>& socket,
    std::optional<tlm_dmi>& cache) {
  bool hit = false;
  if (config_.enable_dmi && cache && covers(*cache, tx)) {
    // Copy the descriptor because invalidation may clear the cache during wait.
    const auto grant = *cache;
    hit = memory.access(tx, delay, &grant);
  } else {
    socket->b_transport(tx, delay);
  }
  if (hit) {
    ++counters_.dmi_hits;
  } else if (config_.enable_dmi && tx.is_response_ok() && tx.is_dmi_allowed()) {
    tlm_dmi grant;
    if (socket->get_direct_mem_ptr(tx, grant) && covers(grant, tx)) {
      cache = grant;
      ++counters_.dmi_grants;
    }
  }
  // The cache belongs to the interconnect; upstream initiators must use the
  // normal bus API so all access checks, port contention and counters apply.
  tx.set_dmi_allowed(false);
  return hit;
}

void Interconnect::transport(int id, tlm_generic_payload& tx, sc_time& delay) {
  consume(delay);
  const auto start = sc_time_stamp();
  const auto address = tx.get_address();
  const auto length = tx.get_data_length();
  ++counters_.transactions;
  bool hit = false;
  if (address < kExternalBase) {
    control->b_transport(tx, delay);
  } else if (address < kScratchBase) {
    hit = memory_transport(tx, delay, external_memory_, external,
                           external_cache_);
    if (tx.is_response_ok()) {
      (tx.is_read() ? counters_.external_read_bytes
                    : counters_.external_write_bytes) += length;
    }
  } else if (address < kScratchBase + kAddressWindow) {
    hit = memory_transport(tx, delay, scratch_memory_, scratch, scratch_cache_);
    if (tx.is_response_ok()) {
      (tx.is_read() ? counters_.scratch_read_bytes
                    : counters_.scratch_write_bytes) += length;
    }
  } else {
    tx.set_dmi_allowed(false);
    tx.set_response_status(TLM_ADDRESS_ERROR_RESPONSE);
  }
  consume(delay);
  if (!tx.is_response_ok()) ++counters_.rejected_transactions;
  if (config_.trace_transactions) {
    trace.push_back({id, address, length, tx.get_command(),
                     tx.get_response_status(), start, sc_time_stamp(), hit});
  }
}

Dma::Dma(sc_module_name name, const SocConfig& config, Control& control,
         SocCounters& counters)
    : sc_module(name),
      config_(config),
      control_(control),
      counters_(counters),
      free_slots_("free_slots", config.double_buffer ? 2 : 1) {
  SC_THREAD(load_worker);
  SC_THREAD(store_worker);
}

bool Dma::copy(std::uint64_t from, std::uint64_t to, std::size_t bytes) {
  const auto start = sc_time_stamp();
  std::vector<std::uint8_t> staging(bytes);
  counters_.dma_activity(true);
  const bool ok = transfer(initiator, TLM_READ_COMMAND, from, staging) &&
                  transfer(initiator, TLM_WRITE_COMMAND, to, staging);
  counters_.dma_time += sc_time_stamp() - start;
  counters_.dma_activity(false);
  return ok;
}

void Dma::load_worker() {
  free_slots_.write(0);
  if (config_.double_buffer) free_slots_.write(1);
  while (true) {
    const auto d = control_.take();
    if (!valid_command(config_, d)) {
      control_.complete({d.id, CompletionStatus::InvalidDescriptor});
      continue;
    }
    auto state = std::make_shared<CommandState>();
    state->descriptor = d;
    std::size_t issued = 0;
    for (std::size_t row = 0; row < d.m;) {
      const auto m = std::min<std::size_t>(config_.tile.m, d.m - row);
      for (std::size_t col = 0; col < d.n;) {
        const auto n = std::min<std::size_t>(config_.tile.n, d.n - col);
        const auto slot_start = sc_time_stamp();
        const auto slot = free_slots_.read();
        counters_.slot_wait += sc_time_stamp() - slot_start;
        const auto l = tile_layout(m, n, d.k);
        const auto base = slot_address(config_, slot);
        auto job = std::make_shared<TileJob>(TileJob{state, row, col, slot, l});
        if (!copy(d.a + row * l.row_bytes, base + l.a, m * l.row_bytes) ||
            !copy(d.a_scales + row * l.scale_row_bytes, base + l.a_scales,
                  m * l.scale_row_bytes) ||
            !copy(d.b + col * l.row_bytes, base + l.b, n * l.row_bytes) ||
            !copy(d.b_scales + col * l.scale_row_bytes, base + l.b_scales,
                  n * l.scale_row_bytes)) {
          job->status = CompletionStatus::TransportError;
        }
        ++issued;
        ready.write(job);
        col += n;
      }
      row += m;
    }
    while (state->finished < issued) wait(finished_);
    control_.complete({d.id, state->status});
  }
}

void Dma::store_worker() {
  while (true) {
    const auto job = computed.read();
    const auto& d = job->command->descriptor;
    const auto& l = job->layout;
    const auto base = slot_address(config_, job->slot);
    if (job->status == CompletionStatus::Success) {
      for (std::size_t row = 0; row < l.m; ++row) {
        const auto dest = d.c + ((job->row + row) * d.n + job->col) * 2;
        if (!copy(base + l.c + row * l.n * 2, dest, l.n * 2)) {
          job->status = CompletionStatus::TransportError;
          break;
        }
      }
    }
    if (job->command->status == CompletionStatus::Success)
      job->command->status = job->status;
    ++job->command->finished;
    free_slots_.write(job->slot);
    finished_.notify(SC_ZERO_TIME);
  }
}

TensorEngine::TensorEngine(sc_module_name name, const SocConfig& config,
                           SocCounters& counters)
    : sc_module(name), config_(config), counters_(counters) {
  SC_THREAD(run);
}

void TensorEngine::run() {
  while (true) {
    const auto job = ready.read();
    if (job->status == CompletionStatus::Success) {
      const auto& d = job->command->descriptor;
      const auto& l = job->layout;
      const auto base = slot_address(config_, job->slot);
      Nvfp4Matrix a{l.m, d.k, std::vector<std::uint8_t>(l.m * l.row_bytes),
                    std::vector<std::uint8_t>(l.m * l.scale_row_bytes),
                    d.a_global};
      Nvfp4Matrix b{l.n, d.k, std::vector<std::uint8_t>(l.n * l.row_bytes),
                    std::vector<std::uint8_t>(l.n * l.scale_row_bytes),
                    d.b_global};
      if (!transfer(initiator, TLM_READ_COMMAND, base + l.a, a.packed) ||
          !transfer(initiator, TLM_READ_COMMAND, base + l.a_scales,
                    a.block_scales) ||
          !transfer(initiator, TLM_READ_COMMAND, base + l.b, b.packed) ||
          !transfer(initiator, TLM_READ_COMMAND, base + l.b_scales,
                    b.block_scales)) {
        job->status = CompletionStatus::TransportError;
      } else {
        try {
          const auto values = nvfp4_gemm(a, b, config_.tile);
          const auto macs = std::uint64_t(l.m) * l.n * d.k;
          const sc_time duration(macs / config_.macs_per_ns, SC_NS);
          counters_.compute_activity(true);
          wait(duration);
          counters_.compute_activity(false);
          counters_.compute_time += duration;
          counters_.macs += macs;
          ++counters_.tiles;
          std::vector<std::uint8_t> output(values.size() * 2);
          for (std::size_t i = 0; i < values.size(); ++i) {
            output[2 * i] = static_cast<std::uint8_t>(values[i]);
            output[2 * i + 1] = static_cast<std::uint8_t>(values[i] >> 8);
          }
          if (!transfer(initiator, TLM_WRITE_COMMAND, base + l.c, output)) {
            job->status = CompletionStatus::TransportError;
          }
        } catch (const std::invalid_argument&) {
          job->status = CompletionStatus::NumericalError;
        }
      }
    }
    computed.write(job);
  }
}

bool HostDriver::write(std::uint64_t address,
                       const std::vector<std::uint8_t>& bytes) {
  auto copy = bytes;
  return transfer(initiator, TLM_WRITE_COMMAND, address, copy);
}

bool HostDriver::read(std::uint64_t address, std::vector<std::uint8_t>& bytes) {
  return transfer(initiator, TLM_READ_COMMAND, address, bytes);
}

bool HostDriver::write_reg(unsigned address, std::uint32_t value) {
  std::vector<std::uint8_t> bytes(4);
  store32(bytes.data(), value);
  return write(address, bytes);
}

bool HostDriver::read_reg(unsigned address, std::uint32_t& value) {
  std::vector<std::uint8_t> bytes(4);
  if (!read(address, bytes)) return false;
  value = load32(bytes.data());
  return true;
}

bool HostDriver::submit(const GemmCommand& d) {
  for (auto address : {d.a, d.a_scales, d.b, d.b_scales, d.c}) {
    if (address > UINT32_MAX) return false;
  }
  const std::uint32_t values[] = {d.id,
                                  d.m,
                                  d.n,
                                  d.k,
                                  std::uint32_t(d.a),
                                  std::uint32_t(d.a_scales),
                                  std::uint32_t(d.b),
                                  std::uint32_t(d.b_scales),
                                  std::uint32_t(d.c),
                                  as_bits(d.a_global),
                                  as_bits(d.b_global)};
  for (unsigned i = 0; i < 11; ++i) {
    if (!write_reg(i * 4, values[i])) return false;
  }
  return write_reg(reg::Submit, 1);
}

bool HostDriver::pop_completion(Completion& c) {
  std::uint32_t status;
  if (!read_reg(reg::Status, status) || !(status & reg::CompletionReady))
    return false;
  if (!read_reg(reg::CompletionId, c.id) ||
      !read_reg(reg::CompletionStatus, status))
    return false;
  c.status = static_cast<CompletionStatus>(status);
  return write_reg(reg::Ack, 1);
}

Soc::Soc(sc_module_name name, SocConfig settings)
    : sc_module(name),
      config(checked_config(settings)),
      host("host"),
      control("control", config, counters),
      external("external", kExternalBase, config.external_bytes,
               config.external_bytes_per_ns, config.external_latency_ns,
               config.enable_dmi),
      scratch("scratch", kScratchBase, config.scratch_bytes,
              config.scratch_bytes_per_ns, config.scratch_latency_ns,
              config.enable_dmi),
      bus("bus", config, counters, external, scratch),
      dma("dma", config, control, counters),
      tensor("tensor", config, counters),
      ready_("ready", config.double_buffer ? 2 : 1),
      computed_("computed", config.double_buffer ? 2 : 1) {
  host.initiator.bind(bus.target);
  dma.initiator.bind(bus.target);
  tensor.initiator.bind(bus.target);
  bus.external.bind(external.target);
  bus.scratch.bind(scratch.target);
  bus.control.bind(control.target);
  control.irq(irq);
  dma.ready(ready_);
  tensor.ready(ready_);
  tensor.computed(computed_);
  dma.computed(computed_);
}

}  // namespace fp4soc
