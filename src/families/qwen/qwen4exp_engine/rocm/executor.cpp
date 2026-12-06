#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

std::shared_ptr<SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  std::call_once(snapshot_allocator_once_, [&] {
    // Admission reserved the lazy scratch; snapshots must not consume it.
    snapshot_allocator_ = std::make_shared<SnapshotAllocator>(
        DeferredScratchBytes() + kSnapshotDeviceSlackBytes);
  });
  return snapshot_allocator_;
}

void SnapshotState::Preserve(std::uint32_t position, std::uint32_t mtp_position,
                             std::uint32_t blocks, std::uint32_t mtp_blocks,
                             bool detach) const {
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& region : regions_) {
    auto rows = region.draft ? mtp_position : position;
    if (region.pooled)
      rows = region.draft ? mtp_blocks : blocks;
    const auto keep = std::uint64_t{rows} * region.row_bytes;
    if (keep < region.pending_bytes) {
      if (!transfer)
        transfer = registry_->allocator->Transfer();
      transfer->Copy(region.host + keep,
                     static_cast<const std::uint8_t*>(region.device) + keep,
                     region.pending_bytes - keep);
      region.pending_bytes = keep;
    }
    if (detach)
      region.live_bytes = std::min(region.live_bytes, keep);
  }
}

void SnapshotState::Materialize() const {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void SnapshotState::MaterializeLocked() const {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    PopulateSnapshotPrefix(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  Preserve(0, 0, 0, 0, false);
  if (mutable_storage_) {
    PopulateSnapshotPrefix(payload_ + mutable_offset_, mutable_bytes_);
    transfer->Copy(payload_ + mutable_offset_, mutable_device_, mutable_bytes_);
    mutable_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t SnapshotState::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (mutable_storage_ ? mutable_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::uint32_t position,
                                std::uint32_t mtp_position,
                                std::uint32_t blocks,
                                std::uint32_t mtp_blocks) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<SnapshotState::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<SnapshotState>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= kSnapshotReuseBytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        auto rows = region.draft ? mtp_position : position;
        if (region.pooled)
          rows = region.draft ? mtp_blocks : blocks;
        const auto keep = std::uint64_t{rows} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<SnapshotState::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      auto rows = region.draft ? mtp_position : position;
      if (region.pooled)
        rows = region.draft ? mtp_blocks : blocks;
      const auto keep = std::uint64_t{rows} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!snapshots_ || (position >= snapshot_position_ &&
                      mtp_position >= snapshot_mtp_position_))
    return;
  std::lock_guard lock(snapshots_->mutex);
  if (snapshots_->failure)
    std::rethrow_exception(snapshots_->failure);
  const auto ratio = owner_->config().compress_ratio;
  snapshots_->Preserve(position, mtp_position,
                       ratio ? std::min(blocks_, position / ratio) : 0,
                       ratio ? std::min(mtp_.blocks, mtp_position / ratio) : 0);
  snapshot_position_ = std::min(snapshot_position_, position);
  snapshot_mtp_position_ = std::min(snapshot_mtp_position_, mtp_position);
}

Session::~Session() {
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  (void)hipFree(rollback_table_);
  (void)hipFree(ring_allocation_);
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  // A streamed-expert session keeps its load-time rollback reservation through
  // every reset and restore; release it here, after the graphs that may
  // reference those rows are gone. Non-streamed sessions already freed theirs
  // in TrimRollback(0), so this loop is empty for them.
  for (void* allocation : rollback_allocations_) {
    (void)hipFree(allocation);
  }
  state_.reset();
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->snapshot_position_ =
      std::max(source->snapshot_position_, state->snapshot_position_);
  source->snapshot_mtp_position_ =
      std::max(source->snapshot_mtp_position_, state->snapshot_mtp_position_);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->snapshots_.reset();
}

std::size_t Executor::CheckpointSlotBytes(const Session& session) const {
  const auto& c = config();
  std::size_t floats =
      has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
  for (const auto& linear : session.linear_)
    if (linear.state)
      floats +=
          std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels() +
          std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (c.ple_layer >= 0)
    floats += std::size_t{c.PleConvHistory()} * c.HcDim();
  if (dflash2())  // the drafter's window (PrefillCheckpoint::dflash_window)
    floats += std::size_t{kDflashPrefillRows} * c.hidden_size / 2;
  return floats * sizeof(float);
}

bool Executor::ReservePrefillCheckpoint(const Session& session) const {
  if (checkpoint_storage_[0])
    return true;
  try {
    // Forward scratch is shared by the executor. The checkpoint is frozen
    // into private snapshot storage before another session can reuse it.
    // DeferredScratchBytes reserved it, so it may take its own reservation.
    checkpoint_storage_[0] =
        GetSnapshotAllocator()->AllocateReserved(CheckpointSlotBytes(session));
  } catch (const SnapshotDeviceExhausted&) {
    return false;
  }
  return true;
}

void Executor::ReleasePassCheckpointStorage() const noexcept {
  for (std::uint32_t slot = 1; slot < kMaxPassCheckpoints; ++slot)
    checkpoint_storage_[slot].reset();
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg, std::uint32_t slot, std::uint32_t previous) const {
  if (!MaterializeGdn(source, error_msg))
    return nullptr;
  // Any prefix of a text pass: the recurrences store their state when they
  // reach its last row, convolution and PLE histories copy the rows before
  // it, attention splits its query groups there (as a pass ending there
  // would), and the K/V rows and raw indexer keys before it stay in place
  // because the ring holds top_k + max_batch rows.
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      slot >= kMaxPassCheckpoints || previous >= prefix ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in a text pass");
    return nullptr;
  }
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_
          ? std::min(prefix - previous, options_.max_speculative)
          : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ = c.compress_ratio > 0 && view.position_ > c.indexer_top_k
                     ? view.position_ / c.compress_ratio
                     : source.blocks_;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks = view.mtp_.position > c.indexer_top_k
                           ? view.mtp_.position / c.compress_ratio
                           : source.mtp_.blocks;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  if (!source.snapshots_)
    source.snapshots_ =
        std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
  if (!source.snapshot_lineage_)
    source.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
  view.snapshots_ = source.snapshots_;
  view.snapshot_lineage_ = source.snapshot_lineage_;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto recurrent =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (slot == 0 && !checkpoint_storage_[0]) {
    AssignError(error_msg, "prefill checkpoint arena is not reserved");
    return nullptr;
  }
  if (!checkpoint_storage_[slot]) {
    // Slots above 0 are not reserved: without device headroom the pass ends
    // at the previous checkpoint instead.
    try {
      checkpoint_storage_[slot] =
          GetSnapshotAllocator()->Allocate(CheckpointSlotBytes(source));
    } catch (const std::exception& error) {
      AssignError(error_msg, error.what());
      return nullptr;
    }
  }
  auto* storage = static_cast<float*>(checkpoint_storage_[slot].get());
  for (std::size_t il = 0; il < source.linear_.size(); ++il) {
    if (!source.linear_[il].state)
      continue;
    view.linear_[il].conv_state = storage;
    storage += conv;
    view.linear_[il].state = storage;
    storage += recurrent;
  }
  if (c.ple_layer >= 0) {
    view.ple_history_ = storage;
    storage += std::size_t{c.PleConvHistory()} * c.HcDim();
  }
  if (source.mtp_enabled_) {
    view.mtp_.target_hidden = storage;
    storage += std::size_t{options_.max_speculative} * c.HcDim();
  }
  if (dflash2())
    checkpoint->dflash_window = storage;
  return checkpoint;
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  // Every caller discards or overwrites the recurrent state.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  if (owner_ != nullptr && owner_->options_.streamed_experts) {
    // Rollback rows are reserved for the session's full speculative width at
    // CreateSession when experts stream. Trimming invalidates graphs only; it
    // never releases device memory during a request or reset.
    return;
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ = owner_->RollbackBytes(depth);
  ngram_snapshots_.resize(depth);
}

void Session::Reset(bool reuse_mtp) {
  // Reset leaves append-only rows intact. Preserve them at the first write
  // that would overwrite them, allowing cancellation to resume by rewind.
  // Scratch is overwritten by the next verification. Retaining its stable
  // addresses also retains the graphs; freeing it at every cache reassignment
  // makes later MTP requests allocate and record those shapes again. Its full
  // bound is already included in speculative SessionBytes and AllocatedBytes.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  // Streamed experts reserve that bound at CreateSession and cannot grow it
  // later, so TrimRollback keeps it across resets as well.
  if (!reuse_mtp || !mtp_enabled_)
    TrimRollback(0);
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                             c.SsmConvChannels() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(c.ssm_num_v_heads) *
                        c.ssm_head_dim * c.ssm_head_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

Executor::~Executor() {
  if (route_trace_binary_.is_open()) {
    const std::uint64_t records = route_record_seq_;
    route_trace_binary_.seekp(24, std::ios::beg);
    route_trace_binary_.write(reinterpret_cast<const char*>(&records),
                              sizeof(records));
    route_trace_binary_.flush();
  }
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  expert_cache_.reset();
  DestroyLayerReleaseEvents();
  if (expert_ids_ready_ != nullptr) {
    (void)hipEventDestroy(expert_ids_ready_);
    expert_ids_ready_ = nullptr;
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(hook_park_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_)
    (void)hipFree(p);
  (void)hipFree(verification_penalties_);
  (void)hipFree(dflash_small_);
  (void)hipFree(dflash_wide_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  host_allocations_.Reset();
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  for (hipEvent_t event :
       {side_start_, side_done_, prefetch_fork_, prefetch_done_}) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (prefetch_stream_ != nullptr)
    (void)hipStreamDestroy(prefetch_stream_);
  if (beside_stream_ != nullptr)
    (void)hipStreamDestroy(beside_stream_);
  if (stream_ != nullptr) {
    qwen4exp_mmq_release_stream(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  if (options.ops == nullptr) {
    AssignError(error_msg, "executor needs an operator table");
    return nullptr;
  }
  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  if (const char* env = std::getenv("GUFO_SHADOW_PROBE"))
    e->shadow_probe_enabled_ = env[0] != '\0' && std::string_view(env) != "0";
  e->shadow_raw_ids_enabled_ =
      e->shadow_probe_enabled_ ||
      (options.streamed_experts && options.shadow_prefetch_streak > 0);
  if (e->options_.route_trace_path.empty())
    if (const char* env = std::getenv("GUFO_EXPERT_ROUTE_TRACE"))
      e->options_.route_trace_path = env;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->narrow_batch_ =
      options.narrow_batch == 0
          ? e->options_.max_batch
          : std::min(options.narrow_batch, e->options_.max_batch);
  if (e->narrow_batch_ < e->options_.max_batch) {
    // Wide passes run on their own scratch, mapped only while they run
    // (#952). Without demand mapping, every pass is narrow.
    e->scratch_arena_ = gufo::mem::ScratchArena::Reserve(
        std::size_t{e->options_.max_batch} * kArenaRowBytesBound, error_msg);
    if (!e->scratch_arena_)
      e->options_.max_batch = e->narrow_batch_;
  }
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (qwen4exp_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  if (!Check(PrepareW8A8GemmWave64(), "wide Q8 GEMM preparation", error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->speculative() && !Check(gufo::hip::PrepareBatchedGPUArgmax(),
                                 "MTP argmax preparation", error_msg))
    return nullptr;
  if (e->dflash2()) {
    const std::size_t row = std::size_t{d2::kFeat} * sizeof(_Float16);
    const std::size_t small = kWideRows * row;
    const std::size_t wide =
        (kMaxPassCheckpoints + 1) * kDflashPrefillRows * row;
    if (!Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_small_), small),
               "DFlash2 features", error_msg) ||
        !Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_wide_), wide),
               "DFlash2 features", error_msg))
      return nullptr;
    e->scratch_allocated_bytes_ += small + wide;
  }
  if (!Check(hipStreamCreate(&e->stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreate(&e->side_stream_), "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join event", error_msg) ||
      !Check(hipStreamCreate(&e->prefetch_stream_), "prefetch stream",
             error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_fork_, hipEventDisableTiming),
             "prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_done_, hipEventDisableTiming),
             "prefetch join event", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->beside_stream_, hipStreamNonBlocking),
             "parked session stream", error_msg)) {
    return nullptr;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  if (!e->options_.route_trace_path.empty()) {
    e->route_trace_.open(e->options_.route_trace_path,
                         std::ios::out | std::ios::trunc);
    if (!e->route_trace_) {
      AssignError(error_msg, "failed to open expert route trace: " +
                                 e->options_.route_trace_path);
      return nullptr;
    }
  }
  if (!e->options_.dump_routing_path.empty()) {
    e->route_trace_binary_.open(
        e->options_.dump_routing_path,
        std::ios::out | std::ios::binary | std::ios::trunc);
    if (!e->route_trace_binary_) {
      AssignError(error_msg, "failed to open binary routing trace: " +
                                 e->options_.dump_routing_path);
      return nullptr;
    }
  }
  if (options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "executor context exceeds the model context");
    return nullptr;
  }
  e->context_capacity_ = std::max(c.context_length, options.max_context);
  e->yarn_ = MakeYarnRope(c.rope_scaling, c.rotary_dim, c.rope_theta);
  // With YaRN configured, a session runs unscaled while it fits the native
  // context and takes the smallest whole factor covering its positions past
  // it, up to the configured one (SetYarnFactor re-rotates its cached keys).
  if (c.rope_scaling.Enabled()) {
    e->dynamic_yarn_ = true;
    e->yarn_max_ = c.rope_scaling;
    e->yarn_ = YarnRope{};  // every session starts unscaled
  }
  // Pinned host staging serves both scratch sets: T is the widest pass.
  const std::size_t T = e->options_.max_batch;
  const std::size_t Tn = e->narrow_batch_;
  if (options.streamed_experts) {
    // Routed-ID scratch is owned by this executor's stream pool (see mmid),
    // not frozen process-wide; account its worst-case size in the budget and
    // reserve pool headroom for it alongside the quantized tier's workspace.
    const std::size_t id_rows = T * c.num_experts_used;
    const std::size_t id_blocks = (id_rows + 255) / 256;
    const std::size_t ids_bytes =
        (id_rows + id_blocks * (std::size_t{c.num_experts} + 1)) *
        sizeof(std::int32_t);
    if (ids_bytes >
        std::numeric_limits<std::size_t>::max() - kQfnMmqScratchReserveBytes) {
      AssignError(error_msg, "QFN routed-ID scratch size overflows");
      return nullptr;
    }
    e->qfn_workspace_bytes_ = kQfnMmqScratchReserveBytes + ids_bytes;
    if (qwen4exp_mmq_reserve_scratch_for_stream(
            e->stream_, e->qfn_workspace_bytes_, 1) != 0) {
      AssignError(error_msg, "failed to reserve QFN scratch before inference");
      return nullptr;
    }
  }
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(Tn)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, Tn, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) {
    return Alloc<float>(a, n, error_msg, &e->scratch_allocated_bytes_);
  };
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                                static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                                static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = q8_1(hc_dim);
  s.lo_q8_1 = q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  e->hc_fused_state_ = Alloc<std::uint8_t>(
      a, e->options_.ops->hc_mix_q8_fused_state_bytes(), error_msg);
  e->gdn_fused_state_ = Alloc<std::uint8_t>(a, GdnFusedStateBytes(), error_msg,
                                            &e->scratch_allocated_bytes_);
  e->router_fused_state_ = Alloc<std::uint8_t>(
      a, RouterFusedStateBytes(), error_msg, &e->scratch_allocated_bytes_);
  e->indexer_fused_state_ = Alloc<std::uint8_t>(
      a, IndexerFusedStateBytes(), error_msg, &e->scratch_allocated_bytes_);
  e->mask_words_ = c.SparseMaskWords(e->context_capacity_);
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg,
                                       &e->scratch_allocated_bytes_);
  if (c.ple_layer >= 0) {
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // The quantizer reads each n-gram row once. On this UMA target it can
    // consume the coherent reader buffer directly, without another device
    // allocation or upload. Its address stays fixed for graph replay; the
    // next-chunk prefetch uses separate storage until this forward finishes.
    // Both scratch sets share it, so it holds the widest pass.
    void* pinned = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &pinned, T * c.PleEmbeddingDim() * sizeof(float),
                   hipHostMallocMapped | hipHostMallocCoherent),
               "pinned n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_emb_ = static_cast<float*>(pinned);
    if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                       pinned, 0),
               "mapped n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_rows_.resize(T * c.ple_heads);
    if (ngram)
      ngram->ReserveGather(T * c.ple_heads);
  }
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg,
                                         &e->scratch_allocated_bytes_);
  s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg,
                                        &e->scratch_allocated_bytes_);
  s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg,
                                         &e->scratch_allocated_bytes_);
  // Buffers with a row per pass token, whole at the narrow width.
  if (!e->CarveRowScratch(s, Tn, [&](std::size_t bytes) -> void* {
        return Alloc<std::uint8_t>(a, bytes, error_msg,
                                   &e->scratch_allocated_bytes_);
      }))
    return nullptr;
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  if (options.streamed_experts) {
    e->lookahead_norm_ = f32(T * hc_dim);
    e->lookahead_mixed_ = f32(T * hidden);
    e->lookahead_inject_ = f32(T * c.hc_count * HcInjectParts(hidden));
    e->lookahead_router_ = f32(T * (c.num_experts + 1));
    e->lookahead_ids_ =
        Alloc<std::int32_t>(a, slots, error_msg, &e->scratch_allocated_bytes_);
    e->lookahead_weights_ =
        Alloc<float>(a, slots, error_msg, &e->scratch_allocated_bytes_);
  }
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(
            e->host_allocations_.Allocate(&control, sizeof(Session::Control)),
            "pinned control buffer", error_msg) ||
        !Check(e->host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
               "pinned token buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(
                &logits, static_cast<std::size_t>(e->options_.max_logit_rows) *
                             c.vocab_size * sizeof(float)),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* counts = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tiles,
                   3 * RoutedTileCapacity(slots, c) * sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->tiles_host_capacity_ = 3 * RoutedTileCapacity(slots, c);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  e->wide_mixer_ = c.hc_count == 4 && c.hidden_size % 32 == 0 &&
                   !model.layers().empty() &&
                   model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0;
  if (model.has_mtp() || e->dflash2()) {
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg,
                                          &e->scratch_allocated_bytes_);
    // The draft token and its confidence (float bits), one host transfer.
    s.mtp_token =
        Alloc<std::int32_t>(a, 2, error_msg, &e->scratch_allocated_bytes_);
    s.draft_head_ids = Alloc<std::int32_t>(a, kDraftHeadRows, error_msg,
                                           &e->scratch_allocated_bytes_);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg,
                                     &e->scratch_allocated_bytes_);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg,
                                             &e->scratch_allocated_bytes_);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!Check(e->host_allocations_.Allocate(&e->mtp_token_host_,
                                             2 * sizeof(std::int32_t)),
               "pinned draft token", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->mtp_candidates_host_,
                                             sizeof(MtpCandidateLogits)),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
    const auto rows = std::min<std::size_t>(7, e->options_.max_speculative - 1);
    if (rows != 0) {
      e->verification_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      e->verification_scratch_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      const auto mask_words = (c.vocab_size + 31U) / 32U;
      e->verification_allowed_masks_ = Alloc<std::uint32_t>(
          a, rows * mask_words, error_msg, &e->scratch_allocated_bytes_);
      const auto candidates = rows * (kMtpCandidates + kCompactPenaltyLimit);
      e->verification_candidates_ = Alloc<sampling::LogitCandidate>(
          a, candidates, error_msg, &e->scratch_allocated_bytes_);
      if (!Check(e->host_allocations_.Allocate(
                     &e->verification_allowed_masks_host_,
                     rows * mask_words * sizeof(std::uint32_t)),
                 "pinned verification constraint masks", error_msg) ||
          !Check(e->host_allocations_.Allocate(
                     &e->verification_candidates_host_,
                     candidates * sizeof(sampling::LogitCandidate)),
                 "pinned verification candidates", error_msg) ||
          !Check(hip::AllocateDevice(&e->verification_penalties_,
                                     rows * kCompactPenaltyLimit *
                                         sizeof(sampling::TokenPenalty)),
                 "verification penalties", error_msg))
        return nullptr;
      e->verification_penalty_capacity_ = rows * kCompactPenaltyLimit;
      e->scratch_allocated_bytes_ +=
          rows * kCompactPenaltyLimit * sizeof(sampling::TokenPenalty);
      e->verification_penalty_host_.reserve(e->verification_penalty_capacity_);
    }
  }
  if (options.streamed_experts) {
    const std::size_t batch_logit_bytes =
        std::size_t{8} *
        std::min<std::uint32_t>(8, e->options_.max_logit_rows) * c.vocab_size *
        sizeof(float);
    if (!Check(hip::AllocateDevice(&e->batch_logits_, batch_logit_bytes),
               "batch logits", error_msg)) {
      return nullptr;
    }
    e->scratch_allocated_bytes_ += batch_logit_bytes;
    if (!Check(e->host_allocations_.Allocate(&e->batch_controls_,
                                             8 * sizeof(Session::Control)),
               "pinned decode controls", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->batch_candidates_host_,
                                             8 * sizeof(MtpCandidateLogits)),
               "pinned batch candidates", error_msg)) {
      return nullptr;
    }
    for (std::size_t i = 0; i < 8; ++i)
      std::construct_at(e->batch_candidates_host_ + i);
    if (c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4) {
      const std::size_t batch_gdn_bytes =
          std::size_t{c.num_layers} * 8 * sizeof(GdnBatchItem);
      if (!Check(e->host_allocations_.Allocate(
                     &e->batch_gdn_host_, batch_gdn_bytes, hipHostMallocMapped),
                 "pinned batched recurrent descriptors", error_msg) ||
          !Check(
              hipHostGetDevicePointer(reinterpret_cast<void**>(&e->batch_gdn_),
                                      e->batch_gdn_host_, 0),
              "mapped batched recurrent descriptors", error_msg)) {
        return nullptr;
      }
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  e->narrow_s_ = s;
  e->pass_tokens_base_ = e->narrow_s_.tokens;
  e->scratch_rows_ = e->narrow_batch_;
  if (e->scratch_arena_) {
    // Wide passes run on a second set of the row buffers, whose pages are
    // mapped only while such passes run; every other buffer is shared.
    e->wide_s_ = s;
    if (!e->CarveRowScratch(e->wide_s_, T, [&](std::size_t bytes) {
          e->scratch_allocated_bytes_ += bytes;
          return e->scratch_arena_->Take(bytes, 0, error_msg);
        }))
      return nullptr;
  }
  // Stages attach once the executor's scratch exists, before the first
  // pass (CalibrateDecodeOverlap runs MoE layers).
  {
    namespace fn = ext::qwen::qwen4exp;
    static fn::Stages gguf_stages;
    e->stages_ = options.stages != nullptr ? options.stages : &gguf_stages;
    // An extension's stages may read the recurrent state themselves.
    e->lazy_rollback_ = options.stages == nullptr ||
                        typeid(*options.stages) == typeid(fn::Stages);
    e->stage_impl_.executor = e.get();
    const auto& layers = model.layers();
    e->stage_layers_.reserve(layers.size());
    for (std::size_t il = 0; il < layers.size(); ++il)
      e->stage_layers_.push_back(
          fn::LayerAccess::Make(&layers[il], static_cast<std::uint32_t>(il)));
    const fn::Limits limits{
        e->options_.max_batch,
        e->narrow_batch_,
        e->options_.max_context,
        e->stage_layers_,
        ToTensor(model.output()),
        model.has_mtp() ? fn::LayerAccess::Make(&model.mtp(), fn::Layer::kMtp)
                        : fn::Layer{}};
    const std::size_t bytes = e->stages_->ScratchBytes(limits);
    if (bytes != 0) {
      if (!Check(hipMalloc(&e->stage_scratch_, bytes), "stage scratch",
                 error_msg))
        return nullptr;
      e->allocations_.push_back(e->stage_scratch_);
    }
    if (!e->stages_->Attach({e->stage_scratch_, bytes, e->stream_, limits},
                            error_msg))
      return nullptr;
    e->prompt_layer_hook_ = (e->stages_->Hooks() & fn::kPromptLayers) != 0;
    if (e->prompt_layer_hook_)
      e->prompt_layers_ = layers;
  }
  if (!e->CalibrateDecodeOverlap(error_msg))
    return nullptr;
  // The weight prefetch adds cross-stream dependencies of the same kind as
  // the shared-expert overlap; where those cost more than the overlap saves
  // (issue #1107), the prefetch would too.
  e->decode_prefetch_ = e->decode_overlap_;
  return e;
}

ext::qwen::qwen4exp::Layer Executor::LayerHandle(
    const DeviceLayer& l) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  const auto& layers = model_->layers();
  if (&l >= layers.data() && &l < layers.data() + layers.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - layers.data()));
  if (!prompt_layers_.empty() && &l >= prompt_layers_.data() &&
      &l < prompt_layers_.data() + prompt_layers_.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - prompt_layers_.data()));
  if (!streamed_layers_.empty() && &l >= streamed_layers_.data() &&
      &l < streamed_layers_.data() + streamed_layers_.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - streamed_layers_.data()));
  return fn::LayerAccess::Make(&l, fn::Layer::kMtp);
}

ext::qwen::qwen4exp::StageContext Executor::StageCtx(
    const DeviceLayer* l, std::uint32_t n_tokens,
    std::string* error_msg) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  return {
      stream_,         prefill_phase ? fn::Phase::kPrompt : fn::Phase::kDecode,
      n_tokens,        l != nullptr ? LayerHandle(*l) : fn::Layer{},
      stage_defaults_, stage_scratch_,
      error_msg};
}

bool Executor::StageLinear(const DeviceTensor& w,
                           const ext::qwen::qwen4exp::LinearInput& in,
                           float* out, std::uint32_t n_tokens,
                           std::string* error_msg) const {
  return stages_->Linear(StageCtx(nullptr, n_tokens, error_msg), ToTensor(w),
                         in, out);
}

bool Executor::StageGroup(std::span<const ext::qwen::qwen4exp::LinearJob> jobs,
                          const ext::qwen::qwen4exp::LinearInput& in,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  return stages_->LinearGroup(StageCtx(nullptr, n_tokens, error_msg), jobs, in);
}

bool Executor::PromptLayer(std::uint32_t il, std::uint32_t n_tokens,
                           const DeviceLayer** layer,
                           std::string* error_msg) const {
  namespace fn = ext::qwen::qwen4exp;
  fn::LayerEdit edit = fn::LayerAccess::MakeEdit(&prompt_layers_[il], il);
  fn::StageContext ctx = StageCtx(&prompt_layers_[il], n_tokens, error_msg);
  bool use = false;
  if (!stages_->PromptLayer(ctx, edit, &use))
    return false;
  if (use)
    *layer = &prompt_layers_[il];
  return true;
}

bool Executor::CarveRowScratch(
    Scratch& s, std::size_t T,
    const std::function<void*(std::size_t)>& allocate) const {
  const Config& c = config();
  const DeviceModel& model = *model_;
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  bool ok = true;
  const auto bytes = [&](std::size_t count) {
    void* p = allocate(count);
    ok = ok && p != nullptr;
    return p;
  };
  const auto f32 = [&](std::size_t n) {
    return static_cast<float*>(bytes(n * sizeof(float)));
  };
  const auto i32 = [&](std::size_t n) {
    return static_cast<std::int32_t*>(bytes(n * sizeof(std::int32_t)));
  };
  s.tokens = i32(T);
  s.x_half = bytes(T * model.max_half_cols() * sizeof(std::uint16_t));
  s.x_q8t = bytes(Q8TiledBytes(T, model.max_q8_cols()));
  s.res = f32(T * hc_dim);
  s.xn = f32(T * hc_dim);
  s.xn_half = static_cast<__half*>(bytes(T * hc_dim * sizeof(__half)));
  s.xn_q8t = bytes(Q8TiledBytes(T, hc_dim));
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T *
      (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
       c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim + mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return false;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz + T * c.SsmConvChannels();
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = i32(shadow_raw_ids_enabled_ ? 2 * slots : slots);
  const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
  s.rows_token = i32(compact);
  s.rows_slot = i32(compact);
  s.routed_tiles = i32(3 * RoutedTileCapacity(slots, c));
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half =
      static_cast<__half*>(bytes(T * c.shared_expert_ff * sizeof(__half)));
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
  }
  return ok;
}

bool Executor::AcquireWidePasses() const {
  if (!scratch_arena_)
    return false;
  if (scratch_arena_->transient_mapped())
    return true;
  // The wide set plus room for what the pass maps itself (its K/V and
  // checkpoint pages) must fit the device heap after the state promised to
  // sessions, and leave the host its free floor. Mapping may reclaim clean
  // page cache: 55-91 ms for the 4.6 GiB set with no compaction stalls,
  // while only prefills run. The RAM cache's pages are pinned and stay.
  const std::size_t bytes = scratch_arena_->transient_bytes() + kWidePassSpare;
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (gufo::mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (free_bytes < bytes ||
      gufo::mem::HostAvailableBytes() < gufo::mem::HostFreeFloorBytes() + bytes)
    return false;
  return scratch_arena_->MapTransient(nullptr);
}

void Executor::ReleaseWidePasses() const {
  // Nothing reads the wide set once the pass that used it returned: only
  // the shared pinned n-gram buffer outlives it, for the next prefetch.
  // Unmapping waits for in-flight GPU work (10-15 ms measured).
  if (!scratch_arena_ || !scratch_arena_->transient_mapped() ||
      wide_pass_running_)
    return;
  scratch_arena_->ReleaseTransient();
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  const auto& layers = model_->layers();
  if (options_.streamed_experts ||
      std::any_of(layers.begin(), layers.end(),
                  [](const DeviceLayer& l) { return l.experts_streamed; }))
    return true;
  // Only Q8_0 shared experts overlap (see Moe).
  if (std::none_of(layers.begin(), layers.end(), [](const DeviceLayer& l) {
        return l.shexp_gate.type == GgmlType::kQ8_0 &&
               l.shexp_up.type == GgmlType::kQ8_0 &&
               l.shexp_down.type == GgmlType::kQ8_0;
      }))
    return true;
  // One decode row through every layer: the weights stream from memory as
  // they do in decode instead of being reread from cache.
  std::vector<float> row(config().hidden_size);
  for (std::size_t i = 0; i < row.size(); ++i)
    row[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
  if (!Check(hipMemcpy(s_.mixed, row.data(), row.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "overlap calibration input", error_msg))
    return false;
  // Time eager passes, not graph replays. The fork/join cost shows up in eager
  // passes too, so they rank the layouts the same way (Windows/TheRock 10.0:
  // eager 9.8 ms serial vs 12.7 ms overlapped, replays 8.9 vs 12.9 ms).
  // Capturing a graph this early instead left that process's decode about
  // 0.7% slower. Alternate the layouts and keep each one's fastest pass; the
  // first round grows the GEMM tier's arena and is not timed.
  const auto dispatch = SavedDispatch();
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (const auto& l : layers) {
        // In decode the HC mixer rewrites each layer's MoE input, which
        // invalidates the converted-input caches. Clear them here too, so
        // every layer converts its input instead of reusing the previous
        // layer's copy of the same s_.mixed.
        DropReadyQ8();
        q8t_src_ = nullptr;
        half_src_ = nullptr;
        if (!Moe(l, s_.mixed, s_.block_out, 1, error_msg))
          return false;
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg))
        return false;
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  DispatchState() = dispatch;
  // A tie keeps the serial layout. The layouts' outputs are identical, so
  // either choice changes only speed.
  decode_overlap_ = best[1] < best[0];
  return true;
}

bool Executor::EnableExpertCache(
    std::size_t budget_bytes, gufo::storage::SsdStats* stats,
    float cache_prior_bias,
    gufo::storage::ExpertCacheManager::VictimPolicy victim_policy,
    std::string* error_msg, std::span<const std::uint32_t> slot_profile,
    bool scale_slot_profile,
    std::span<const gufo::storage::SlotMarginalCurve> demand_curves) {
  if (expert_cache_ != nullptr || budget_bytes == 0) {
    AssignError(error_msg, "expert cache is already enabled or has no budget");
    return false;
  }
  const auto& layers = model_->layers();
  const std::size_t num_experts = config().num_experts;
  if (num_experts == 0 || config().num_experts_used == 0 ||
      layers.size() > std::numeric_limits<std::size_t>::max() / num_experts ||
      options_.max_batch >
          std::numeric_limits<std::size_t>::max() / config().num_experts_used) {
    AssignError(error_msg, "expert cache staging dimensions overflow");
    return false;
  }
  expert_ids_capacity_ =
      static_cast<std::size_t>(options_.max_batch) * config().num_experts_used;
  const std::size_t map_count = layers.size() * num_experts;
  const std::size_t staging_factor = shadow_raw_ids_enabled_ ? 2 : 1;
  if (expert_ids_capacity_ > std::numeric_limits<std::size_t>::max() /
                                 (staging_factor * sizeof(std::int32_t)) ||
      map_count >
          std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t)) {
    AssignError(error_msg, "expert cache pinned buffer size overflows");
    return false;
  }
  if (!Check(host_allocations_.Allocate(
                 &expert_ids_host_,
                 staging_factor * expert_ids_capacity_ * sizeof(std::int32_t)),
             "pinned router IDs", error_msg) ||
      !Check(host_allocations_.Allocate(
                 &expert_slot_ids_host_,
                 expert_ids_capacity_ * sizeof(std::int32_t)),
             "pinned expert slot IDs", error_msg) ||
      !Check(host_allocations_.Allocate(&expert_id_to_slot_host_,
                                        map_count * sizeof(std::int32_t),
                                        hipHostMallocMapped),
             "mapped expert indirection table", error_msg) ||
      !Check(hipHostGetDevicePointer(
                 reinterpret_cast<void**>(&expert_id_to_slot_device_),
                 expert_id_to_slot_host_, 0),
             "mapped expert indirection device pointer", error_msg) ||
      !Check(hipEventCreateWithFlags(&expert_ids_ready_, hipEventDisableTiming),
             "expert IDs ready event", error_msg)) {
    return false;
  }
  const auto specs = model_->StreamedLayerSpecs();
  expert_cache_ = gufo::storage::ExpertCacheManager::Create(
      specs, budget_bytes, config().num_experts_used, config().num_experts,
      std::span<std::int32_t>(expert_id_to_slot_host_, map_count), error_msg,
      stats, cache_prior_bias, victim_policy, 1024, slot_profile,
      scale_slot_profile, demand_curves);
  if (expert_cache_ == nullptr)
    return false;
  streamed_layers_ = layers;
  const auto& views = expert_cache_->layer_views();
  for (std::size_t i = 0; i < streamed_layers_.size() && i < views.size();
       ++i) {
    if (!views[i].experts_streamed)
      continue;
    streamed_layers_[i].expert_cache_slots = views[i].expert_cache_slots;
    streamed_layers_[i].ffn_gate_exps.data = views[i].device_arenas[0];
    streamed_layers_[i].ffn_gate_exps.experts = views[i].expert_cache_slots;
    streamed_layers_[i].ffn_up_exps.data = views[i].device_arenas[1];
    streamed_layers_[i].ffn_up_exps.experts = views[i].expert_cache_slots;
    streamed_layers_[i].ffn_down_exps.data = views[i].device_arenas[2];
    streamed_layers_[i].ffn_down_exps.experts = views[i].expert_cache_slots;
  }
  if (!prompt_layers_.empty())
    prompt_layers_ = streamed_layers_;
  if (!CreateLayerReleaseEvents(layers.size(), error_msg))
    return false;
  if (shadow_probe_enabled_)
    shadow_probe_layers_.resize(layers.size());
  if (options_.shadow_prefetch_streak > 0) {
    shadow_candidates_.resize(layers.size());
    shadow_last_pass_.resize(layers.size());
    shadow_evidence_.resize(layers.size());
  }
  gufo::storage::ExpertCacheManager::WarmupResult warmup;
  if (!expert_cache_->Prewarm(&warmup, error_msg))
    return false;
  if (route_trace_.is_open()) {
    const std::lock_guard<std::mutex> lock(route_trace_mutex_);
    route_trace_ << "{\"format\":\"gufo-expert-route-v1\","
                 << "\"num_experts\":" << config().num_experts << ','
                 << "\"experts_used\":" << config().num_experts_used << ','
                 << "\"slots_per_layer\":" << expert_cache_->slots_per_layer()
                 << "}\n";
    if (!route_trace_) {
      AssignError(error_msg, "failed to write expert route trace header");
      return false;
    }
  }
  if (route_trace_binary_.is_open()) {
    const std::lock_guard<std::mutex> lock(route_trace_mutex_);
    const std::uint16_t version = 1;
    const std::uint16_t header_bytes = 32;
    const std::uint32_t num_experts_u32 = config().num_experts;
    const std::uint32_t experts_used = config().num_experts_used;
    const std::uint32_t num_layers = static_cast<std::uint32_t>(layers.size());
    const std::uint32_t flags = 0x3;
    const std::uint64_t record_count = 0;
    route_trace_binary_.write("GURT", 4);
    route_trace_binary_.write(reinterpret_cast<const char*>(&version),
                              sizeof(version));
    route_trace_binary_.write(reinterpret_cast<const char*>(&header_bytes),
                              sizeof(header_bytes));
    route_trace_binary_.write(reinterpret_cast<const char*>(&num_experts_u32),
                              sizeof(num_experts_u32));
    route_trace_binary_.write(reinterpret_cast<const char*>(&experts_used),
                              sizeof(experts_used));
    route_trace_binary_.write(reinterpret_cast<const char*>(&num_layers),
                              sizeof(num_layers));
    route_trace_binary_.write(reinterpret_cast<const char*>(&flags),
                              sizeof(flags));
    route_trace_binary_.write(reinterpret_cast<const char*>(&record_count),
                              sizeof(record_count));
    route_trace_binary_.flush();
    if (!route_trace_binary_) {
      AssignError(error_msg, "failed to write binary routing trace header");
      return false;
    }
  }
  std::clog << "expert_cache_prewarm slots_per_layer="
            << expert_cache_->slots_per_layer()
            << " bytes=" << warmup.bytes_read << " elapsed_ms="
            << std::chrono::duration<double, std::milli>(warmup.elapsed).count()
            << '\n';
  return true;
}

void Executor::FinishAllExpertPrefetch() const noexcept {
  if (expert_cache_ != nullptr)
    expert_cache_->FinishAllPrefetch();
}

std::size_t Executor::ExpertCacheBytes() const noexcept {
  return expert_cache_ != nullptr ? expert_cache_->allocated_bytes() : 0;
}

std::uint32_t Executor::ExpertCacheSlots() const noexcept {
  return expert_cache_ != nullptr ? expert_cache_->slots_per_layer() : 0;
}

const DeviceLayer& Executor::Layer(std::uint32_t index) const noexcept {
  if (!streamed_layers_.empty() && index < streamed_layers_.size())
    return streamed_layers_[index];
  return model_->layers()[index];
}

bool Executor::CaptureExpertIds(const std::int32_t* ids, std::size_t count,
                                std::string* error_msg) const {
  const std::size_t staging_capacity =
      (shadow_raw_ids_enabled_ ? 2 : 1) * expert_ids_capacity_;
  if (ids == nullptr || count == 0 || count > staging_capacity ||
      expert_ids_host_ == nullptr || expert_ids_ready_ == nullptr) {
    AssignError(error_msg, "router ID capture exceeds pinned staging capacity");
    return false;
  }
  return Check(
             hipMemcpyAsync(expert_ids_host_, ids, count * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost, stream_),
             "router IDs download", error_msg) &&
         Check(hipEventRecord(expert_ids_ready_, stream_),
               "router IDs ready event", error_msg) &&
         Check(hipEventSynchronize(expert_ids_ready_), "router IDs ready",
               error_msg);
}

bool Executor::CreateLayerReleaseEvents(std::size_t layers,
                                        std::string* error_msg) {
  DestroyLayerReleaseEvents();
  layer_release_events_.assign(layers, nullptr);
  layer_release_pending_.assign(layers, 0);
  pending_layer_releases_.clear();
  for (std::size_t layer = 0; layer < layers; ++layer) {
    if (!Check(hipEventCreateWithFlags(&layer_release_events_[layer],
                                       hipEventDisableTiming),
               "layer release event", error_msg)) {
      DestroyLayerReleaseEvents();
      return false;
    }
  }
  return true;
}

void Executor::DestroyLayerReleaseEvents() {
  for (hipEvent_t event : layer_release_events_) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  layer_release_events_.clear();
  layer_release_pending_.clear();
  pending_layer_releases_.clear();
}

bool Executor::RecordLayerRelease(std::uint32_t layer,
                                  std::string* error_msg) const {
  if (expert_cache_ == nullptr || layer >= layer_release_events_.size() ||
      layer_release_events_[layer] == nullptr) {
    AssignError(error_msg, "layer release event is unavailable");
    if (expert_cache_ != nullptr)
      expert_cache_->Release(layer);
    return false;
  }
  if (layer_release_pending_[layer] &&
      !RetireLayerRelease(layer, true, error_msg)) {
    return false;
  }
  if (!Check(hipEventRecord(layer_release_events_[layer], stream_),
             "layer completion event", error_msg)) {
    // The stream is already unhealthy; still release the pins so a failed
    // forward cannot retain them across turns.
    (void)hipStreamSynchronize(stream_);
    expert_cache_->Release(layer);
    return false;
  }
  layer_release_pending_[layer] = 1;
  pending_layer_releases_.push_back(layer);
  RetireCompletedLayerReleases();
  while (pending_layer_releases_.size() > kMaxPendingLayerReleases) {
    const std::uint32_t oldest = pending_layer_releases_.front();
    if (!RetireLayerRelease(oldest, true, error_msg))
      return false;
    if (!pending_layer_releases_.empty() &&
        pending_layer_releases_.front() == oldest) {
      // The event was already retired; remove the stale queue entry.
      pending_layer_releases_.erase(pending_layer_releases_.begin());
    }
  }
  return true;
}

bool Executor::RetireLayerRelease(std::uint32_t layer, bool wait,
                                  std::string* error_msg) const {
  if (expert_cache_ == nullptr || layer >= layer_release_events_.size() ||
      !layer_release_pending_[layer] ||
      layer_release_events_[layer] == nullptr) {
    return true;
  }
  if (wait) {
    if (!Check(hipEventSynchronize(layer_release_events_[layer]),
               "layer pin retirement", error_msg)) {
      // A failed stream must not leave cache pins behind.
      expert_cache_->Release(layer);
      layer_release_pending_[layer] = 0;
      const auto found = std::find(pending_layer_releases_.begin(),
                                   pending_layer_releases_.end(), layer);
      if (found != pending_layer_releases_.end())
        pending_layer_releases_.erase(found);
      return false;
    }
  } else if (hipEventQuery(layer_release_events_[layer]) != hipSuccess) {
    return true;
  }
  expert_cache_->Release(layer);
  layer_release_pending_[layer] = 0;
  const auto found = std::find(pending_layer_releases_.begin(),
                               pending_layer_releases_.end(), layer);
  if (found != pending_layer_releases_.end())
    pending_layer_releases_.erase(found);
  return true;
}

void Executor::RetireCompletedLayerReleases() const {
  if (expert_cache_ == nullptr || pending_layer_releases_.empty())
    return;
  std::size_t kept = 0;
  for (std::size_t index = 0; index < pending_layer_releases_.size(); ++index) {
    const std::uint32_t layer = pending_layer_releases_[index];
    if (layer < layer_release_events_.size() && layer_release_pending_[layer] &&
        hipEventQuery(layer_release_events_[layer]) == hipSuccess) {
      expert_cache_->Release(layer);
      layer_release_pending_[layer] = 0;
      continue;
    }
    pending_layer_releases_[kept++] = layer;
  }
  pending_layer_releases_.resize(kept);
}

void Executor::DrainPendingLayerReleases() const {
  if (expert_cache_ == nullptr)
    return;
  const bool any_pending =
      std::any_of(layer_release_pending_.begin(), layer_release_pending_.end(),
                  [](std::uint8_t pending) { return pending != 0; });
  if (!any_pending) {
    pending_layer_releases_.clear();
    return;
  }
  // A forward always ends after the stream drains (success) or must be
  // quiesced before returning a failure. One stream barrier is enough to make
  // every recorded completion event safe to release, and avoids trusting an
  // event after a stream error.
  (void)hipStreamSynchronize(stream_);
  // Scan every layer rather than only the queue so an exception or an earlier
  // failure cannot leave a pending flag that outlives the forward pass.
  for (std::size_t layer = 0; layer < layer_release_pending_.size(); ++layer) {
    if (!layer_release_pending_[layer])
      continue;
    expert_cache_->Release(static_cast<std::uint32_t>(layer));
    layer_release_pending_[layer] = 0;
  }
  pending_layer_releases_.clear();
}

void Executor::BeginSpeculativeDemandTelemetry(std::uint32_t rows) const {
  verify_telemetry_rows_ = std::min(rows, kVerifyTelemetryRows);
  for (std::uint32_t row = 0; row < kVerifyTelemetryRows; ++row) {
    verify_row_cold_experts_[row] = 0;
    verify_row_cold_bytes_[row] = 0;
    verify_row_late_join_ns_[row] = 0;
    verify_row_demand_read_ns_[row] = 0;
  }
}

Executor::SpeculativeDemandTotals Executor::TakeSpeculativeDemandTotals(
    std::uint32_t keep) const {
  SpeculativeDemandTotals totals;
  for (std::uint32_t row = 0; row < verify_telemetry_rows_; ++row) {
    const std::uint64_t stall =
        verify_row_late_join_ns_[row] + verify_row_demand_read_ns_[row];
    if (row >= keep) {
      totals.tail_cold_experts += verify_row_cold_experts_[row];
      totals.tail_cold_bytes += verify_row_cold_bytes_[row];
      totals.tail_stall_nanoseconds += stall;
    } else {
      totals.prefix_cold_experts += verify_row_cold_experts_[row];
      totals.prefix_cold_bytes += verify_row_cold_bytes_[row];
      totals.prefix_stall_nanoseconds += stall;
    }
  }
  verify_telemetry_rows_ = 0;
  return totals;
}

bool Executor::PrefetchCandidates(
    std::span<const std::int32_t> candidate_tokens,
    std::string* error_msg) const {
  if (expert_cache_ == nullptr || candidate_tokens.empty())
    return true;
  const std::size_t slots = expert_cache_->slots_for_layer(0);
  const std::size_t max_prefetch = std::min<std::size_t>(16, slots / 3);
  if (max_prefetch == 0)
    return true;
  // Keep the historical layer-0 token-prior prefetch for baselines.
  if (!expert_cache_->PrefetchTokenPriors(0, candidate_tokens, max_prefetch,
                                          error_msg)) {
    expert_cache_->FinishPrefetch(0);
    return false;
  }
  // Lookahead already warms the next two layers. Fan token priors out to the
  // remaining horizon with a small per-layer cap so speculative bytes stay
  // bounded and demand slots retain their top-k headroom.
  const std::uint32_t layer_count =
      static_cast<std::uint32_t>(std::min<std::size_t>(
          options_.prefetch_layers_ahead, expert_cache_->layer_count()));
  const std::size_t fanout_slots =
      std::min<std::size_t>({4, max_prefetch, slots / 4});
  if (fanout_slots == 0)
    return true;
  for (std::uint32_t layer = 3; layer < layer_count; ++layer) {
    if (!expert_cache_->PrefetchTokenPriors(layer, candidate_tokens,
                                            fanout_slots, error_msg)) {
      expert_cache_->FinishPrefetch(layer);
      return false;
    }
  }
  return true;
}

void Executor::RecordShadowProbe(std::uint32_t layer, std::uint32_t rows,
                                 std::uint32_t used) const noexcept {
  if (!shadow_probe_enabled_ || layer >= shadow_probe_layers_.size() ||
      rows == 0 || used == 0 || expert_ids_host_ == nullptr ||
      expert_id_to_slot_host_ == nullptr) {
    return;
  }
  const std::uint32_t num_experts = config().num_experts;
  if (num_experts == 0 || num_experts > 512)
    return;
  auto& st = shadow_probe_layers_[layer];
  const std::uint64_t pass = ++st.decode_passes;
  if (rows >= 2)
    ++st.multirow_passes;
  st.row0_selections += used;
  st.all_rows_selections += static_cast<std::uint64_t>(rows) * used;

  const std::size_t id_count = static_cast<std::size_t>(rows) * used;
  const std::int32_t* biased_base = expert_ids_host_;
  const std::int32_t* raw_base = expert_ids_host_ + id_count;
  const std::int32_t* slot_map =
      expert_id_to_slot_host_ + static_cast<std::size_t>(layer) * num_experts;

  std::array<std::uint8_t, 512> row0_overridden_nonres_set{};
  std::array<std::uint8_t, 512> anyrow_overridden_nonres_set{};
  std::array<std::uint8_t, 512> row0_sync_miss_set{};
  std::array<std::uint8_t, 512> anyrow_sync_miss_set{};
  std::array<std::uint8_t, 512> early_override_rows{};
  std::array<std::uint8_t, 512> all_override_rows{};
  // Best (lowest) unbiased raw-router rank at which the expert appeared while
  // suppressed by the residency bonus. `raw_ids` is written in descending
  // probability order, so slot 0 is the #1 raw expert.
  std::array<std::uint8_t, 512> raw_rank_best;
  raw_rank_best.fill(0xFF);

  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::int32_t* b_row =
        biased_base + static_cast<std::size_t>(r) * used;
    const std::int32_t* u_row = raw_base + static_cast<std::size_t>(r) * used;
    for (std::uint32_t s = 0; s < used; ++s) {
      const std::int32_t be = b_row[s];
      if (be >= 0 && static_cast<std::uint32_t>(be) < num_experts) {
        if (slot_map[be] < 0) {
          anyrow_sync_miss_set[static_cast<std::size_t>(be)] = 1;
          if (r == 0)
            row0_sync_miss_set[static_cast<std::size_t>(be)] = 1;
        }
      }
    }
    for (std::uint32_t s = 0; s < used; ++s) {
      const std::int32_t ue = u_row[s];
      if (ue < 0 || static_cast<std::uint32_t>(ue) >= num_experts)
        continue;
      bool in_biased = false;
      for (std::uint32_t bs = 0; bs < used; ++bs) {
        if (b_row[bs] == ue) {
          in_biased = true;
          break;
        }
      }
      if (in_biased)
        continue;
      if (s < raw_rank_best[static_cast<std::size_t>(ue)])
        raw_rank_best[static_cast<std::size_t>(ue)] =
            static_cast<std::uint8_t>(s);
      if (r == 0)
        ++st.row0_overridden_any;
      if (slot_map[ue] < 0) {
        ++st.all_rows_overridden_nonres;
        anyrow_overridden_nonres_set[static_cast<std::size_t>(ue)] = 1;
        ++all_override_rows[static_cast<std::size_t>(ue)];
        if (r <= 2)
          ++early_override_rows[static_cast<std::size_t>(ue)];
        if (r == 0) {
          ++st.row0_overridden_nonres;
          row0_overridden_nonres_set[static_cast<std::size_t>(ue)] = 1;
        }
      }
    }
  }

  for (std::uint32_t e = 0; e < num_experts; ++e) {
    const bool ov_any = anyrow_overridden_nonres_set[e] != 0;
    const bool miss_any = anyrow_sync_miss_set[e] != 0;
    const bool ov_r0 = row0_overridden_nonres_set[e] != 0;
    const bool miss_r0 = row0_sync_miss_set[e] != 0;

    // 1. Evaluate pending MTP quorum conversions from pass T-2 or T-1.
    const bool q_early2 = early_override_rows[e] >= 2;
    const bool q_all2 = all_override_rows[e] >= 2;
    const bool q_all3 = all_override_rows[e] >= 3;
    const std::uint64_t prior_any = st.last_override_pass_anyrow[e];
    const bool w4_any = ov_any && prior_any != 0 && pass - prior_any <= 4;
    const bool rule_ok[ShadowProbeLayer::kTriggerRules] = {
        w4_any, q_early2 && w4_any, q_all3, q_all2 && w4_any};
    const auto trigger_cell =
        [&](std::uint32_t c) -> ShadowProbeLayer::TriggerCell& {
      return st.trigger_cells[c / ShadowProbeLayer::kTriggerRules]
                             [c % ShadowProbeLayer::kTriggerRules];
    };
    const auto check_quorum_conv =
        [&](std::uint64_t& pending_pass, std::uint8_t& mask,
            std::uint64_t& conv_ov, std::uint64_t& conv_miss,
            std::uint64_t& conv_either) {
          if (pending_pass == 0)
            return;
          if (pass - pending_pass > 2) {
            pending_pass = 0;
            mask = 0;
            return;
          }
          if (ov_any && (mask & 1u) == 0) {
            ++conv_ov;
            if (mask == 0)
              ++conv_either;
            mask |= 1u;
          }
          if (miss_any && (mask & 2u) == 0) {
            ++conv_miss;
            if (mask == 0)
              ++conv_either;
            mask |= 2u;
          }
        };
    check_quorum_conv(st.pending_q_early2_pass[e], st.pending_q_early2_mask[e],
                      st.q_early2_conv_override, st.q_early2_conv_miss,
                      st.q_early2_conv_either);
    check_quorum_conv(st.pending_q_all2_pass[e], st.pending_q_all2_mask[e],
                      st.q_all2_conv_override, st.q_all2_conv_miss,
                      st.q_all2_conv_either);
    check_quorum_conv(st.pending_q_all3_pass[e], st.pending_q_all3_mask[e],
                      st.q_all3_conv_override, st.q_all3_conv_miss,
                      st.q_all3_conv_either);

    // 2. Check override -> sync cold miss within 4 decode passes.
    if (miss_r0) {
      ++st.row0_sync_misses;
      if (st.last_override_pass_row0[e] != 0 &&
          pass - st.last_override_pass_row0[e] <= 4) {
        ++st.override_to_sync_miss_w4_row0;
      }
    }
    if (miss_any) {
      ++st.all_rows_sync_misses;
      if (st.last_override_pass_anyrow[e] != 0 &&
          pass - st.last_override_pass_anyrow[e] <= 4) {
        ++st.override_to_sync_miss_w4_anyrow;
      }
      // Attribute telegraphed misses to trigger cells that fired in the
      // previous 4 passes. Consuming the timestamp keeps each miss counted
      // once per cell so `miss_hits / triggers` stays a true precision.
      for (std::uint32_t c = 0; c < ShadowProbeLayer::kTriggerCells; ++c) {
        const std::uint64_t last = st.trigger_last[c][e];
        if (last != 0 && pass - last <= 4) {
          ++trigger_cell(c).miss_hits;
          st.trigger_last[c][e] = 0;
        }
      }
    }

    // 3. Cross-step streak and window-4 repeat on row 0.
    if (ov_r0) {
      const std::uint64_t prev = st.last_override_pass_row0[e];
      if (prev != 0 && pass - prev <= 4) {
        ++st.w4_repeats;
        if (pass - prev > 1)
          ++st.w4_nonconsec_repeats;
      }
      st.last_override_pass_row0[e] = pass;
      const std::uint16_t cur = ++st.streak[e];
      ++st.s1;
      if (cur == 2)
        ++st.s2;
      else if (cur == 3)
        ++st.s3;
      else if (cur >= 4)
        ++st.s4_plus;
    } else {
      st.streak[e] = 0;
    }

    if (ov_any)
      st.last_override_pass_anyrow[e] = pass;

    // 4. Arm new intra-batch MTP quorum events on this pass.
    if (early_override_rows[e] >= 2) {
      ++st.q_early2_events;
      st.pending_q_early2_pass[e] = pass;
      st.pending_q_early2_mask[e] = 0;
    }
    if (all_override_rows[e] >= 2) {
      ++st.q_all2_events;
      st.pending_q_all2_pass[e] = pass;
      st.pending_q_all2_mask[e] = 0;
    }
    if (all_override_rows[e] >= 3) {
      ++st.q_all3_events;
      st.pending_q_all3_pass[e] = pass;
      st.pending_q_all3_mask[e] = 0;
    }

    // 5. Score candidate shadow-prefetch trigger rules. Rank index `ri`
    // admits unbiased raw slots `0..kTriggerRanks[ri]`.
    if (ov_any && (st.trigger_prev_mask[e] & 0xFFFFFu) != 0) {
      for (std::uint32_t c = 0; c < ShadowProbeLayer::kTriggerCells; ++c) {
        if ((st.trigger_prev_mask[e] & (1u << c)) != 0)
          ++trigger_cell(c).next_pass_repeat;
      }
    }
    std::uint32_t mask = 0;
    if (ov_any && raw_rank_best[e] != 0xFF) {
      constexpr std::uint32_t kRanks[ShadowProbeLayer::kTriggerRanks] = {
          1, 2, 3, 4, 9};
      const std::uint8_t rank = raw_rank_best[e];
      for (std::uint32_t ri = 0; ri < ShadowProbeLayer::kTriggerRanks; ++ri) {
        if (rank > kRanks[ri])
          continue;
        for (std::uint32_t rule = 0; rule < ShadowProbeLayer::kTriggerRules;
             ++rule) {
          if (!rule_ok[rule])
            continue;
          const std::uint32_t c = ri * ShadowProbeLayer::kTriggerRules + rule;
          ++trigger_cell(c).triggers;
          st.trigger_last[c][e] = pass;
          mask |= 1u << c;
        }
      }
    }
    st.trigger_prev_mask[e] = mask;
  }
}

void Executor::RecordShadowCandidates(std::uint32_t layer, std::uint32_t rows,
                                      std::uint32_t used) const noexcept {
  if (options_.shadow_prefetch_streak == 0 || prefill_phase ||
      layer >= shadow_candidates_.size() || rows == 0 || used == 0 ||
      expert_ids_host_ == nullptr || expert_id_to_slot_host_ == nullptr)
    return;
  const std::uint32_t num_experts = config().num_experts;
  if (num_experts == 0 || num_experts > 512)
    return;
  if (layer == 0)
    ++shadow_pass_;
  const std::uint64_t pass = shadow_pass_;
  if (pass == 0)
    return;
  const std::size_t id_count = static_cast<std::size_t>(rows) * used;
  const std::int32_t* biased_base = expert_ids_host_;
  const std::int32_t* raw_base = expert_ids_host_ + id_count;
  const std::int32_t* slot_map =
      expert_id_to_slot_host_ + static_cast<std::size_t>(layer) * num_experts;
  const std::uint32_t max_rank =
      std::min<std::uint32_t>(options_.shadow_prefetch_max_rank, 31);

  // A single-session verify pass keeps per-row evidence: the accepted prefix
  // is only known after the forward, so the persistent streak state must not
  // be advanced here. The evidence is tagged with this pass and consumed by
  // ResolveShadowPass(accepted_rows).
  ShadowEvidence* evidence = nullptr;
  if (shadow_verify_pass_ && layer < shadow_evidence_.size()) {
    evidence = &shadow_evidence_[layer];
    if (evidence->seen_rows.size() != num_experts) {
      evidence->seen_rows.assign(num_experts, 0);
      evidence->low_rank_rows.assign(num_experts, 0);
    } else if (evidence->pass != pass) {
      std::fill(evidence->seen_rows.begin(), evidence->seen_rows.end(), 0);
      std::fill(evidence->low_rank_rows.begin(), evidence->low_rank_rows.end(),
                0);
    }
    evidence->pass = pass;
  }

  std::array<std::uint8_t, 512> row_hits{};
  std::array<std::uint8_t, 512> rank_best;
  rank_best.fill(0xFF);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::int32_t* b_row =
        biased_base + static_cast<std::size_t>(r) * used;
    const std::int32_t* u_row = raw_base + static_cast<std::size_t>(r) * used;
    for (std::uint32_t s = 0; s < used; ++s) {
      const std::int32_t ue = u_row[s];
      if (ue < 0 || static_cast<std::uint32_t>(ue) >= num_experts)
        continue;
      bool in_biased = false;
      for (std::uint32_t bs = 0; bs < used; ++bs) {
        if (b_row[bs] == ue) {
          in_biased = true;
          break;
        }
      }
      if (in_biased)
        continue;
      const auto expert = static_cast<std::size_t>(ue);
      if (row_hits[expert] != 0xFF)
        ++row_hits[expert];
      if (s < rank_best[expert])
        rank_best[expert] = static_cast<std::uint8_t>(s);
      if (evidence != nullptr && r < 64) {
        evidence->seen_rows[expert] |= std::uint64_t{1} << r;
        if (s <= max_rank)
          evidence->low_rank_rows[expert] |= std::uint64_t{1} << r;
      }
    }
  }

  const std::uint32_t streak = options_.shadow_prefetch_streak;
  auto& out = shadow_candidates_[layer];
  out.count = 0;
  // Queue at most kShadowCandidateCap experts, best unbiased rank first. On a
  // verify pass this is a provisional intra-pass prefetch; only
  // ResolveShadowPass() commits it against the accepted prefix.
  for (std::uint32_t rank = 0;
       rank <= max_rank && out.count < kShadowCandidateCap; ++rank) {
    std::int32_t chosen = -1;
    for (std::uint32_t e = 0; e < num_experts; ++e) {
      const auto expert = static_cast<std::size_t>(e);
      if (row_hits[expert] < streak || rank_best[expert] != rank)
        continue;
      if (slot_map[expert] >= 0)
        continue;
      chosen = static_cast<std::int32_t>(e);
      break;
    }
    if (chosen < 0)
      continue;
    auto& last = shadow_last_pass_[layer][static_cast<std::size_t>(chosen)];
    if (last != 0 && pass - last < 2) {
      ++shadow_skipped_cooldown_;
      continue;
    }
    out.experts[out.count++] = chosen;
    ++shadow_queued_;
    if (evidence != nullptr) {
      ++shadow_provisional_queued_;
    } else {
      last = pass;
    }
  }
  if (evidence != nullptr && options_.shadow_accepted_only)
    out.count = 0;
  for (std::uint32_t e = 0; e < num_experts; ++e) {
    const auto expert = static_cast<std::size_t>(e);
    if (row_hits[expert] >= streak && rank_best[expert] > max_rank &&
        slot_map[expert] < 0)
      ++shadow_skipped_rank_;
  }
}

void Executor::ResolveShadowPass(std::uint32_t accepted_rows) const noexcept {
  ++shadow_resolve_calls_;
  if (options_.shadow_prefetch_streak == 0 || !shadow_verify_pass_ ||
      shadow_evidence_.empty() || accepted_rows == 0 ||
      expert_id_to_slot_host_ == nullptr)
    return;
  ++shadow_resolve_verify_;
  const std::uint32_t num_experts = config().num_experts;
  if (num_experts == 0 || num_experts > 512)
    return;
  const std::uint64_t accepted = accepted_rows >= 64
                                     ? ~std::uint64_t{0}
                                     : (std::uint64_t{1} << accepted_rows) - 1;
  const std::uint32_t streak = options_.shadow_prefetch_streak;
  const std::uint64_t pass = shadow_pass_;
  for (std::size_t layer = 0;
       layer < shadow_evidence_.size() && layer < shadow_last_pass_.size();
       ++layer) {
    ShadowEvidence& evidence = shadow_evidence_[layer];
    if (evidence.pass != pass || evidence.seen_rows.empty())
      continue;
    ++shadow_resolve_layers_;
    const std::int32_t* slot_map =
        expert_id_to_slot_host_ + layer * num_experts;
    for (std::uint32_t e = 0; e < num_experts; ++e) {
      const auto expert = static_cast<std::size_t>(e);
      const std::uint64_t seen = evidence.seen_rows[expert];
      const std::uint64_t low_rank = evidence.low_rank_rows[expert];
      const auto accepted_hits =
          static_cast<std::uint32_t>(std::popcount(seen & accepted));
      const bool low_rank_accepted = (low_rank & accepted) != 0;
      if (accepted_hits >= streak && low_rank_accepted)
        ++shadow_accepted_evidence_;
      if (slot_map[expert] < 0 && accepted_hits >= streak &&
          low_rank_accepted) {
        auto& last = shadow_last_pass_[layer][expert];
        if (last != 0 && pass - last < 2) {
          ++shadow_skipped_cooldown_;
          continue;
        }
        last = pass;
        ++shadow_accepted_queued_;
      }
      if (static_cast<std::uint32_t>(std::popcount(seen)) >= streak &&
          low_rank != 0 && accepted_hits < streak) {
        ++shadow_tail_evidence_;
        if (slot_map[expert] < 0)
          ++shadow_tail_only_;
      }
    }
    evidence.pass = 0;
  }
}

void Executor::AppendShadowPrediction(
    std::uint32_t target, std::vector<LookaheadPrediction>* predictions,
    bool consume) const {
  if (predictions == nullptr || target >= shadow_candidates_.size() ||
      expert_cache_ == nullptr || prefill_phase)
    return;
  auto& candidates = shadow_candidates_[target];
  if (candidates.count == 0)
    return;
  LookaheadPrediction* prediction = nullptr;
  for (auto& existing : *predictions) {
    if (existing.layer == target) {
      prediction = &existing;
      break;
    }
  }
  if (prediction == nullptr) {
    LookaheadPrediction fresh;
    fresh.layer = target;
    fresh.max_slots =
        std::min<std::size_t>(16, expert_cache_->slots_for_layer(target) / 3);
    predictions->push_back(std::move(fresh));
    prediction = &predictions->back();
  }
  for (std::uint32_t i = 0; i < candidates.count; ++i) {
    const std::int32_t expert = candidates.experts[i];
    if (expert < 0)
      continue;
    if (std::find(prediction->expert_ids.begin(), prediction->expert_ids.end(),
                  expert) != prediction->expert_ids.end())
      continue;
    // Repeat the id so Prefetch's frequency ordering ranks the shadow
    // candidate ahead of resident-heavy lookahead hits, while its frequency
    // map still issues at most one read.
    prediction->expert_ids.insert(prediction->expert_ids.end(),
                                  kShadowPrefetchCopies, expert);
    ++shadow_submitted_;
  }
  if (consume)
    candidates.count = 0;
}

std::string Executor::ShadowProbeReport() const {
  if (!shadow_probe_enabled_ || shadow_probe_layers_.empty())
    return {};
  ShadowProbeLayer tot{};
  for (const auto& l : shadow_probe_layers_) {
    tot.decode_passes = std::max(tot.decode_passes, l.decode_passes);
    tot.multirow_passes = std::max(tot.multirow_passes, l.multirow_passes);
    tot.row0_selections += l.row0_selections;
    tot.all_rows_selections += l.all_rows_selections;
    tot.row0_overridden_any += l.row0_overridden_any;
    tot.row0_overridden_nonres += l.row0_overridden_nonres;
    tot.all_rows_overridden_nonres += l.all_rows_overridden_nonres;
    tot.row0_sync_misses += l.row0_sync_misses;
    tot.all_rows_sync_misses += l.all_rows_sync_misses;
    tot.s1 += l.s1;
    tot.s2 += l.s2;
    tot.s3 += l.s3;
    tot.s4_plus += l.s4_plus;
    tot.w4_repeats += l.w4_repeats;
    tot.w4_nonconsec_repeats += l.w4_nonconsec_repeats;
    tot.override_to_sync_miss_w4_row0 += l.override_to_sync_miss_w4_row0;
    tot.override_to_sync_miss_w4_anyrow += l.override_to_sync_miss_w4_anyrow;
    tot.q_early2_events += l.q_early2_events;
    tot.q_all2_events += l.q_all2_events;
    tot.q_all3_events += l.q_all3_events;
    tot.q_early2_conv_override += l.q_early2_conv_override;
    tot.q_early2_conv_miss += l.q_early2_conv_miss;
    tot.q_early2_conv_either += l.q_early2_conv_either;
    tot.q_all2_conv_override += l.q_all2_conv_override;
    tot.q_all2_conv_miss += l.q_all2_conv_miss;
    tot.q_all2_conv_either += l.q_all2_conv_either;
    tot.q_all3_conv_override += l.q_all3_conv_override;
    tot.q_all3_conv_miss += l.q_all3_conv_miss;
    tot.q_all3_conv_either += l.q_all3_conv_either;
    for (std::uint32_t ri = 0; ri < ShadowProbeLayer::kTriggerRanks; ++ri) {
      for (std::uint32_t rule = 0; rule < ShadowProbeLayer::kTriggerRules;
           ++rule) {
        const auto& src = l.trigger_cells[ri][rule];
        auto& dst = tot.trigger_cells[ri][rule];
        dst.triggers += src.triggers;
        dst.miss_hits += src.miss_hits;
        dst.next_pass_repeat += src.next_pass_repeat;
      }
    }
  }
  const auto pct = [](std::uint64_t num, std::uint64_t den) -> double {
    return den != 0
               ? (100.0 * static_cast<double>(num) / static_cast<double>(den))
               : 0.0;
  };
  std::ostringstream out;
  out << std::fixed << std::setprecision(2) << "shadow_override_probe\n"
      << "  decode_passes_per_layer:        " << tot.decode_passes
      << " (multirow=" << tot.multirow_passes << ")\n"
      << "  row0_selections:                " << tot.row0_selections << '\n'
      << "  all_rows_selections:            " << tot.all_rows_selections << '\n'
      << "  row0_overridden_nonres:         " << tot.row0_overridden_nonres
      << " (" << pct(tot.row0_overridden_nonres, tot.row0_selections) << "%)\n"
      << "  all_rows_overridden_nonres:     " << tot.all_rows_overridden_nonres
      << " (" << pct(tot.all_rows_overridden_nonres, tot.all_rows_selections)
      << "%)\n"
      << "  cross_step_streaks_row0:        s1=" << tot.s1 << " s2=" << tot.s2
      << " (" << pct(tot.s2, tot.s1) << "%) s3=" << tot.s3 << " ("
      << pct(tot.s3, tot.s1) << "%) s4+=" << tot.s4_plus << " ("
      << pct(tot.s4_plus, tot.s1) << "%)\n"
      << "  cross_step_window4_row0:        total=" << tot.w4_repeats << " ("
      << pct(tot.w4_repeats, tot.s1)
      << "%) non_consec=" << tot.w4_nonconsec_repeats << " ("
      << pct(tot.w4_nonconsec_repeats, tot.s1) << "%)\n"
      << "  override_to_sync_miss_w4_row0:  "
      << tot.override_to_sync_miss_w4_row0 << " / " << tot.row0_sync_misses
      << " (" << pct(tot.override_to_sync_miss_w4_row0, tot.row0_sync_misses)
      << "%)\n"
      << "  override_to_sync_miss_w4_any:   "
      << tot.override_to_sync_miss_w4_anyrow << " / "
      << tot.all_rows_sync_misses << " ("
      << pct(tot.override_to_sync_miss_w4_anyrow, tot.all_rows_sync_misses)
      << "%)\n"
      << "  mtp_quorum_early_r0_2_ge2:      events=" << tot.q_early2_events
      << " next2_override=" << tot.q_early2_conv_override << " ("
      << pct(tot.q_early2_conv_override, tot.q_early2_events)
      << "%) next2_sync_miss=" << tot.q_early2_conv_miss << " ("
      << pct(tot.q_early2_conv_miss, tot.q_early2_events)
      << "%) next2_either=" << tot.q_early2_conv_either << " ("
      << pct(tot.q_early2_conv_either, tot.q_early2_events) << "%)\n"
      << "  mtp_quorum_all_rows_ge2:        events=" << tot.q_all2_events
      << " next2_override=" << tot.q_all2_conv_override << " ("
      << pct(tot.q_all2_conv_override, tot.q_all2_events)
      << "%) next2_sync_miss=" << tot.q_all2_conv_miss << " ("
      << pct(tot.q_all2_conv_miss, tot.q_all2_events)
      << "%) next2_either=" << tot.q_all2_conv_either << " ("
      << pct(tot.q_all2_conv_either, tot.q_all2_events) << "%)\n"
      << "  mtp_quorum_all_rows_ge3:        events=" << tot.q_all3_events
      << " next2_override=" << tot.q_all3_conv_override << " ("
      << pct(tot.q_all3_conv_override, tot.q_all3_events)
      << "%) next2_sync_miss=" << tot.q_all3_conv_miss << " ("
      << pct(tot.q_all3_conv_miss, tot.q_all3_events)
      << "%) next2_either=" << tot.q_all3_conv_either << " ("
      << pct(tot.q_all3_conv_either, tot.q_all3_events) << "%)\n"
      << "  shadow_trigger_grid (per-cell recall vs tele_any="
      << tot.override_to_sync_miss_w4_anyrow
      << "; trig/pass counts events per decode pass over all layers):\n";
  {
    constexpr const char* kRuleNames[ShadowProbeLayer::kTriggerRules] = {
        "w4_any", "q_e2&w4", "q_all3", "q_all2&w4"};
    constexpr std::uint32_t kRanks[ShadowProbeLayer::kTriggerRanks] = {1, 2, 3,
                                                                       4, 9};
    for (std::uint32_t rule = 0; rule < ShadowProbeLayer::kTriggerRules;
         ++rule) {
      out << "    rule=" << kRuleNames[rule] << '\n';
      for (std::uint32_t ri = 0; ri < ShadowProbeLayer::kTriggerRanks; ++ri) {
        const auto& cell = tot.trigger_cells[ri][rule];
        out << "      R<=" << kRanks[ri] << "  triggers=" << cell.triggers
            << " ("
            << (tot.decode_passes != 0
                    ? static_cast<double>(cell.triggers) /
                          static_cast<double>(tot.decode_passes)
                    : 0.0)
            << "/pass) recall="
            << pct(cell.miss_hits, tot.override_to_sync_miss_w4_anyrow)
            << "% precision=" << pct(cell.miss_hits, cell.triggers)
            << "% next_pass_repeat="
            << pct(cell.next_pass_repeat, cell.triggers) << "%\n";
      }
    }
  }
  out << "  per_layer (s1/s2/w4/q_e2/q_a2/q_a3/miss_w4_any/misses_any):";
  for (std::size_t i = 0; i < shadow_probe_layers_.size(); ++i) {
    const auto& l = shadow_probe_layers_[i];
    out << " L" << i << '=' << l.s1 << '/' << l.s2 << '/' << l.w4_repeats << '/'
        << l.q_early2_events << '/' << l.q_all2_events << '/' << l.q_all3_events
        << '/' << l.override_to_sync_miss_w4_anyrow << '/'
        << l.all_rows_sync_misses;
  }
  out << '\n';
  return out.str();
}

std::string Executor::ShadowPrefetchReport() const {
  if (options_.shadow_prefetch_streak == 0)
    return {};
  std::ostringstream out;
  out << "shadow_prefetch\n"
      << "  streak:                  " << options_.shadow_prefetch_streak
      << '\n'
      << "  max_rank:                " << options_.shadow_prefetch_max_rank
      << '\n'
      << "  accepted_only:           "
      << (options_.shadow_accepted_only ? "yes" : "no") << '\n'
      << "  shadow_queued:           " << shadow_queued_ << '\n'
      << "  shadow_submitted:        " << shadow_submitted_ << '\n'
      << "  shadow_provisional:      " << shadow_provisional_queued_ << '\n'
      << "  shadow_accepted:         " << shadow_accepted_queued_ << '\n'
      << "  shadow_tail_only:        " << shadow_tail_only_ << '\n'
      << "  shadow_resolve_calls:    " << shadow_resolve_calls_ << '\n'
      << "  shadow_resolve_verify:   " << shadow_resolve_verify_ << '\n'
      << "  shadow_resolve_layers:   " << shadow_resolve_layers_ << '\n'
      << "  shadow_accepted_evidence:" << shadow_accepted_evidence_ << '\n'
      << "  shadow_tail_evidence:    " << shadow_tail_evidence_ << '\n'

      << "  shadow_skipped_cooldown: " << shadow_skipped_cooldown_ << '\n'
      << "  shadow_skipped_rank:     " << shadow_skipped_rank_ << '\n';
  return out.str();
}

bool Executor::PredictLookahead(const DeviceLayer& layer, const float* residual,
                                std::uint32_t rows,
                                std::vector<LookaheadPrediction>* predictions,
                                std::string* error_msg) const {
  if (expert_cache_ == nullptr || !layer.experts_streamed || rows == 0)
    return true;
  if (predictions == nullptr) {
    AssignError(error_msg, "lookahead prediction output is null");
    return false;
  }
  predictions->clear();
  predictions->reserve(3);
  const Config& c = config();
  const std::uint32_t first = layer.layer_index + 1;
  // Layers 0 and 1 have no preceding layer in the same pass; warm them from
  // the tail of the current pass for the next one.
  const std::uint32_t wrap_target =
      c.num_layers >= 2 && layer.layer_index == c.num_layers - 2
          ? 0
          : (c.num_layers >= 2 && layer.layer_index == c.num_layers - 1
                 ? 1
                 : c.num_layers);
  if (first >= c.num_layers) {
    if (wrap_target < c.num_layers)
      AppendShadowPrediction(wrap_target, predictions, true);
    return true;
  }
  const std::size_t prefetch_limit =
      std::min<std::size_t>(16, expert_cache_->slots_for_layer(first) / 3);
  if (prefetch_limit == 0)
    return true;
  if (residual == nullptr || lookahead_norm_ == nullptr ||
      lookahead_mixed_ == nullptr || lookahead_inject_ == nullptr ||
      lookahead_router_ == nullptr || lookahead_ids_ == nullptr ||
      lookahead_weights_ == nullptr) {
    AssignError(error_msg, "lookahead router scratch is not allocated");
    return false;
  }

  const Scratch base = s_;
  const std::uint32_t base_inject_parts = inject_parts_;
  const auto restore_scratch = [&] {
    UseScratch(base);
    inject_parts_ = base_inject_parts;
  };
  Scratch lookahead = base;
  lookahead.xn = lookahead_norm_;
  lookahead.mixed = lookahead_mixed_;
  lookahead.inject = lookahead_inject_;
  const std::size_t id_count =
      static_cast<std::size_t>(rows) * c.num_experts_used;
  for (std::uint32_t distance = 1; distance <= 2; ++distance) {
    if (distance > c.num_layers - first)
      break;
    const std::uint32_t target_index = first + distance - 1;
    const DeviceLayer& target = Layer(target_index);
    if (!target.experts_streamed || target.hc_ffn.norm.empty() ||
        target.hc_ffn.down.empty() || target.hc_ffn.up.empty() ||
        target.router.empty())
      continue;

    UseScratch(lookahead);
    const bool prepared =
        HcMix(target.hc_ffn, residual, false, s_.mixed, s_.inject, rows,
              error_msg) &&
        Dense(target.router, s_.mixed, lookahead_router_, rows, error_msg);
    if (!prepared) {
      restore_scratch();
      return false;
    }
    const std::int32_t* residency = nullptr;
    if (options_.cache_router_bonus != 0.0F &&
        expert_id_to_slot_device_ != nullptr &&
        target_index >= options_.cache_router_bonus_skip_layers)
      residency = expert_id_to_slot_device_ +
                  static_cast<std::size_t>(target_index) * c.num_experts;
    RouterTopK(lookahead_router_, c.num_experts + 1, lookahead_ids_,
               lookahead_weights_, rows, c.num_experts, c.num_experts_used,
               stream_, residency, options_.cache_router_bonus,
               options_.cache_router_bonus_core);
    if (!Check(hipGetLastError(), "lookahead router", error_msg) ||
        !CaptureExpertIds(lookahead_ids_, id_count, error_msg)) {
      restore_scratch();
      return false;
    }
    LookaheadPrediction prediction;
    prediction.layer = target_index;
    prediction.max_slots = std::min<std::size_t>(
        16, expert_cache_->slots_for_layer(target_index) / 3);
    prediction.expert_ids.assign(expert_ids_host_, expert_ids_host_ + id_count);
    predictions->push_back(std::move(prediction));
    AppendShadowPrediction(target_index, predictions, distance == 1);
  }
  if (wrap_target < c.num_layers)
    AppendShadowPrediction(wrap_target, predictions, true);
  restore_scratch();
  return true;
}

void Executor::SubmitLookaheadPrefetch(
    std::span<const LookaheadPrediction> predictions, bool prefill) const {
  if (expert_cache_ == nullptr)
    return;
  for (const auto& prediction : predictions) {
    std::string prefetch_error;
    if (!expert_cache_->Prefetch(prediction.layer, prediction.expert_ids,
                                 prediction.max_slots, &prefetch_error, prefill,
                                 true)) {
      expert_cache_->FinishPrefetch(prediction.layer);
    }
  }
}

bool Executor::WriteRouteTrace(std::uint32_t layer, bool prefill,
                               std::uint32_t rows, std::uint32_t experts_used,
                               std::span<const std::int32_t> expert_ids,
                               std::span<const std::uint32_t> windows,
                               std::span<const RouteTracePass> passes,
                               std::span<const std::int32_t> desk_experts,
                               std::span<const std::int32_t> resident_experts,
                               std::string* error_msg) const {
  if (!route_trace_.is_open() && !route_trace_binary_.is_open())
    return true;
  if (experts_used == 0 ||
      static_cast<std::size_t>(rows) >
          std::numeric_limits<std::size_t>::max() / experts_used ||
      expert_ids.size() != static_cast<std::size_t>(rows) * experts_used) {
    AssignError(error_msg, "expert route trace record has invalid dimensions");
    return false;
  }
  std::uint64_t window_rows = 0;
  for (const std::uint32_t count : windows)
    window_rows += count;
  if (window_rows != rows) {
    AssignError(error_msg, "expert route trace window sizes do not match rows");
    return false;
  }

  const std::lock_guard<std::mutex> lock(route_trace_mutex_);
  if (route_trace_.is_open()) {
    route_trace_ << "{\"layer\":" << layer << ",\"phase\":\""
                 << (prefill ? "prefill" : "decode") << "\",\"rows\":" << rows
                 << ",\"used\":" << experts_used << ",\"windows\":[";
    for (std::size_t i = 0; i < windows.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << windows[i];
    }
    route_trace_ << "],\"ids\":[";
    for (std::size_t i = 0; i < expert_ids.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << expert_ids[i];
    }
    route_trace_ << "],\"passes\":[";
    for (std::size_t i = 0; i < passes.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << "{\"first\":" << passes[i].first_row
                   << ",\"rows\":" << passes[i].rows << ",\"ids\":[";
      for (std::size_t j = 0; j < passes[i].experts.size(); ++j) {
        if (j != 0)
          route_trace_ << ',';
        route_trace_ << passes[i].experts[j];
      }
      route_trace_ << "]}";
    }
    route_trace_ << "],\"desk\":[";
    for (std::size_t i = 0; i < desk_experts.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << desk_experts[i];
    }
    route_trace_ << "],\"resident\":[";
    for (std::size_t i = 0; i < resident_experts.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << resident_experts[i];
    }
    route_trace_ << "]}\n";
    route_trace_.flush();
    if (!route_trace_) {
      AssignError(error_msg, "failed while writing expert route trace");
      return false;
    }
  }

  if (route_trace_binary_.is_open()) {
    const auto write_pod = [&](const auto& value) {
      route_trace_binary_.write(reinterpret_cast<const char*>(&value),
                                sizeof(value));
    };
    std::uint64_t payload_bytes =
        static_cast<std::uint64_t>(windows.size()) * 4 +
        static_cast<std::uint64_t>(expert_ids.size()) * 4 +
        static_cast<std::uint64_t>(desk_experts.size()) * 4 +
        static_cast<std::uint64_t>(resident_experts.size()) * 4;
    for (const auto& pass : passes)
      payload_bytes += 16 + static_cast<std::uint64_t>(pass.experts.size()) * 4;
    const std::uint32_t record_seq = route_record_seq_++;
    const std::uint32_t forward_seq = route_forward_seq_;
    const std::uint16_t record_kind = passes.empty() ? 0 : 1;
    const std::uint16_t layer16 = static_cast<std::uint16_t>(layer);
    const std::uint32_t phase = prefill ? 1 : 0;
    const std::uint32_t slots =
        expert_cache_ != nullptr ? expert_cache_->slots_for_layer(layer) : 0;
    const std::uint32_t reserved = 0;
    write_pod(record_seq);
    write_pod(forward_seq);
    write_pod(record_kind);
    write_pod(layer16);
    write_pod(phase);
    write_pod(rows);
    write_pod(experts_used);
    write_pod(slots);
    write_pod(static_cast<std::uint32_t>(windows.size()));
    write_pod(static_cast<std::uint32_t>(expert_ids.size()));
    write_pod(static_cast<std::uint32_t>(passes.size()));
    write_pod(static_cast<std::uint32_t>(desk_experts.size()));
    write_pod(static_cast<std::uint32_t>(resident_experts.size()));
    write_pod(static_cast<std::uint32_t>(payload_bytes));
    write_pod(reserved);
    for (const std::uint32_t count : windows)
      write_pod(count);
    for (const std::int32_t expert : expert_ids)
      write_pod(expert);
    for (const auto& pass : passes) {
      write_pod(pass.first_row);
      write_pod(pass.rows);
      write_pod(static_cast<std::uint32_t>(pass.experts.size()));
      write_pod(reserved);
      for (const std::int32_t expert : pass.experts)
        write_pod(expert);
    }
    for (const std::int32_t expert : desk_experts)
      write_pod(expert);
    for (const std::int32_t expert : resident_experts)
      write_pod(expert);
    route_trace_binary_.flush();
    if (!route_trace_binary_) {
      AssignError(error_msg, "failed while writing binary routing trace");
      return false;
    }
  }
  return true;
}

bool Executor::StreamedMoeRows(const DeviceLayer& layer, const float* x,
                               float* out, std::uint32_t rows,
                               std::string* error_msg,
                               std::uint32_t compute_group_rows,
                               std::span<const LookaheadPrediction> lookahead,
                               bool defer_epilogue) const {
  if (expert_cache_ == nullptr) {
    AssignError(error_msg, "streamed experts have no enabled cache");
    return false;
  }
  // Keep the current layer's in-flight prefetch alive so Resolve can promote
  // and wait on it. Retire it only after the layer's demand resolves (and
  // before this path submits its own L+2 prediction), or on early errors.
  struct PrefetchRetirement {
    gufo::storage::ExpertCacheManager* cache;
    std::uint32_t layer;
    bool retired{false};

    ~PrefetchRetirement() { Retire(); }

    void Retire() noexcept {
      if (!retired && cache != nullptr) {
        cache->FinishPrefetch(layer);
        retired = true;
      }
    }
  } prefetch_retirement{expert_cache_.get(), layer.layer_index};
  const auto& c = config();
  const std::uint32_t used = c.num_experts_used;
  std::uint32_t available_slots =
      expert_cache_->demand_slots_available(layer.layer_index);
  if (available_slots < used) {
    // A tiny budget may leave too few slots once prefetch pins are counted.
    // Fall back to the old ordering rather than failing the layer.
    prefetch_retirement.Retire();
    available_slots = expert_cache_->demand_slots_available(layer.layer_index);
  }
  const std::uint32_t default_group_rows = available_slots / std::max(used, 1u);
  const std::uint32_t rows_per_compute_group =
      compute_group_rows == 0 ? default_group_rows : compute_group_rows;
  if (rows_per_compute_group == 0) {
    AssignError(error_msg, "expert cache cannot hold one routed token");
    return false;
  }
  const std::size_t id_count = static_cast<std::size_t>(rows) * used;
  const bool capture_shadow_raw =
      shadow_raw_ids_enabled_ && !prefill_phase &&
      options_.cache_router_bonus != 0.0F &&
      expert_id_to_slot_device_ != nullptr &&
      layer.layer_index >= options_.cache_router_bonus_skip_layers;
  const std::size_t capture_count =
      capture_shadow_raw ? (2 * id_count) : id_count;
  if (used == 0 || id_count > expert_ids_capacity_ ||
      !CaptureExpertIds(s_.ids, capture_count, error_msg)) {
    if (error_msg != nullptr && error_msg->empty())
      AssignError(error_msg,
                  "router ID window exceeds pinned staging capacity");
    return false;
  }
  if (capture_shadow_raw) {
    if (shadow_probe_enabled_)
      RecordShadowProbe(layer.layer_index, rows, used);
    if (options_.shadow_prefetch_streak > 0)
      RecordShadowCandidates(layer.layer_index, rows, used);
  }

  const Scratch base = s_;
  DeviceLayer resident_layer = Layer(layer.layer_index);
  resident_layer.experts_streamed = false;
  if (pass_tokens_base_ != nullptr && tokens_host_ != nullptr) {
    const auto token_offset =
        static_cast<std::size_t>(base.tokens - pass_tokens_base_);
    expert_cache_->RecordTokenRouting(
        layer.layer_index,
        std::span<const std::int32_t>(tokens_host_ + token_offset, rows),
        std::span<const std::int32_t>(expert_ids_host_, id_count));
  }
  if (prefill_phase && rows > 64 &&
      DeskRoomHasSlotHeadroom(expert_cache_->slots_for_layer(layer.layer_index),
                              used)) {
    return StreamedMoeRowsDeskRoom(layer, x, out, rows, rows_per_compute_group,
                                   error_msg, lookahead);
  }

  std::vector<std::uint32_t> route_windows;
  for (std::uint32_t first = 0; first < rows;) {
    const std::uint32_t available =
        expert_cache_->demand_slots_available(layer.layer_index);
    if (available < used) {
      AssignError(error_msg, "expert cache cannot hold one routed token");
      UseScratch(base);
      return false;
    }

    // Grow by the original compute group (eight rows for MoeBatch, or the
    // cache-bounded group for ForwardBody). Stop before the first group whose
    // actual unique routed-expert union would consume a protected lookahead
    // slot. This lets wide prefill windows batch more experts than the
    // conservative slots/used estimate without changing arithmetic groups.
    std::vector<std::uint8_t> seen(c.num_experts, 0);
    std::size_t unique = 0;
    std::uint32_t fitting_rows = 0;
    while (first + fitting_rows < rows) {
      const std::uint32_t group_rows = std::min<std::uint32_t>(
          rows_per_compute_group, rows - first - fitting_rows);
      bool fits = true;
      for (std::uint32_t row = 0; row < group_rows && fits; ++row) {
        const std::size_t id_base =
            (static_cast<std::size_t>(first + fitting_rows + row)) * used;
        for (std::uint32_t route = 0; route < used; ++route) {
          const auto expert = expert_ids_host_[id_base + route];
          if (expert < 0 ||
              static_cast<std::uint32_t>(expert) >= c.num_experts) {
            AssignError(error_msg, "router selected an out-of-range expert ID");
            UseScratch(base);
            return false;
          }
          if (!seen[static_cast<std::uint32_t>(expert)]) {
            seen[static_cast<std::uint32_t>(expert)] = 1;
            if (++unique > available) {
              fits = false;
              break;
            }
          }
        }
      }
      if (!fits)
        break;
      fitting_rows += group_rows;
    }

    // Very small budgets may not fit a complete eight-row union. Fall back to
    // the old conservative bound in that case; each row chunk is still
    // resolved once and the existing short-batch arithmetic is retained.
    const std::uint32_t fallback_rows =
        std::min(available / used, rows - first);
    const std::uint32_t bounded_fallback =
        fallback_rows >= rows_per_compute_group
            ? fallback_rows / rows_per_compute_group * rows_per_compute_group
            : fallback_rows;
    const std::uint32_t rows_per_window =
        fitting_rows != 0 ? fitting_rows : bounded_fallback;
    route_windows.push_back(rows_per_window);
    const std::size_t window_ids =
        static_cast<std::size_t>(rows_per_window) * used;
    const std::size_t future_id_count =
        static_cast<std::size_t>(rows - first - rows_per_window) * used;
    const auto* window_experts =
        expert_ids_host_ + static_cast<std::size_t>(first) * used;
    const auto* future_experts = window_experts + window_ids;
    auto* window_slots =
        expert_slot_ids_host_ + static_cast<std::size_t>(first) * used;
    gufo::storage::ExpertCacheManager::ExpertResolveTelemetry demand_telemetry;
    const bool track_demand = verify_telemetry_rows_ != 0 && !prefill_phase &&
                              first + rows_per_window <= verify_telemetry_rows_;
    if (track_demand) {
      demand_telemetry.rows = rows_per_window;
      demand_telemetry.row_cold_experts =
          std::span(verify_row_cold_experts_).subspan(first, rows_per_window);
      demand_telemetry.row_cold_bytes =
          std::span(verify_row_cold_bytes_).subspan(first, rows_per_window);
      demand_telemetry.row_late_join_nanoseconds =
          std::span(verify_row_late_join_ns_).subspan(first, rows_per_window);
      demand_telemetry.row_demand_read_nanoseconds =
          std::span(verify_row_demand_read_ns_).subspan(first, rows_per_window);
    }
    // The same cache layer may have a previous window (prefill) or a previous
    // forward (decode) whose demand pins are waiting on a completion event.
    // Retire it before Resolve, which requires an empty pin set.
    if (!RetireLayerRelease(layer.layer_index, true, error_msg)) {
      UseScratch(base);
      return false;
    }
    if (!expert_cache_->Resolve(
            layer.layer_index,
            std::span<const std::int32_t>(window_experts, window_ids),
            std::span<std::int32_t>(window_slots, window_ids), error_msg,
            std::span<const std::int32_t>(future_experts, future_id_count),
            nullptr, true, prefill_phase, true, rows_per_window, true,
            track_demand ? &demand_telemetry : nullptr)) {
      UseScratch(base);
      return false;
    }
    // A failure between Resolve and the completion event must not strand the
    // window's demand pins.
    struct WindowPinGuard {
      const Executor* executor;
      std::uint32_t layer;
      bool armed{true};
      ~WindowPinGuard() {
        if (!armed || executor->expert_cache_ == nullptr)
          return;
        (void)hipStreamSynchronize(executor->stream_);
        executor->expert_cache_->Release(layer);
      }
    } window_pins{this, layer.layer_index};

    bool ok = true;
    for (std::uint32_t offset = 0; offset < rows_per_window;) {
      const auto absolute_row = first + offset;
      const auto group_remainder = absolute_row % rows_per_compute_group;
      const auto rows_to_group_end =
          group_remainder == 0 ? rows_per_compute_group
                               : rows_per_compute_group - group_remainder;
      const std::uint32_t count =
          std::min({rows_per_compute_group, rows_to_group_end,
                    rows_per_window - offset});
      const std::size_t chunk_id_count = static_cast<std::size_t>(count) * used;
      UseScratch(RowScratch(base, first + offset));
      ok = Check(hipMemcpyAsync(
                     s_.ids,
                     window_slots + static_cast<std::size_t>(offset) * used,
                     chunk_id_count * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_),
                 "expert slot IDs upload", error_msg) &&
           MoeExperts(
               resident_layer,
               x + static_cast<std::size_t>(first + offset) * c.hidden_size,
               out + static_cast<std::size_t>(first + offset) * c.hidden_size,
               count, error_msg, true, true);
      if (!ok)
        break;
      offset += count;
    }
    UseScratch(base);
    if (first + rows_per_window == rows) {
      prefetch_retirement.Retire();
      SubmitLookaheadPrefetch(lookahead, prefill_phase);
    }

    // Defer the pin release until the GEMV completion event is observed.
    // The stream-ordered slot upload above stays alive because every later
    // streamed layer captures its router IDs before reusing the host staging
    // buffer, and multi-window prefill retires the previous window before its
    // next Resolve.
    if (!RecordLayerRelease(layer.layer_index, error_msg))
      return false;
    window_pins.armed = false;
    if (!ok)
      return false;
    first += rows_per_window;
  }
  UseScratch(base);
  MoeEpilogueRows(out, rows, WmmaExperts(resident_layer, rows), defer_epilogue);
  if (!WriteRouteTrace(
          layer.layer_index, prefill_phase, rows, used,
          std::span<const std::int32_t>(expert_ids_host_, id_count),
          route_windows, {}, {}, {}, error_msg)) {
    UseScratch(base);
    return false;
  }
  return true;
}

bool Executor::StreamedMoeRowsDeskRoom(
    const DeviceLayer& layer, const float* x, float* out, std::uint32_t rows,
    std::uint32_t compute_group_rows, std::string* error_msg,
    std::span<const LookaheadPrediction> lookahead) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = expert_cache_->slots_for_layer(layer.layer_index);
  DeviceLayer resident_layer = Layer(layer.layer_index);
  resident_layer.experts_streamed = false;
  if (used == 0 || !DeskRoomHasSlotHeadroom(slots, used) || rows <= 64 ||
      expert_ids_host_ == nullptr || expert_slot_ids_host_ == nullptr ||
      expert_id_to_slot_host_ == nullptr) {
    moe_pending_ = false;
    AssignError(error_msg, "Desk/Room execution has invalid dimensions");
    return false;
  }
  assert(slots >= 2 * used + 1);
  const Scratch base = s_;
  const std::uint32_t group_rows =
      std::max<std::uint32_t>(1, compute_group_rows);
  const std::size_t groups = (rows + group_rows - 1) / group_rows;
  std::vector<std::uint8_t> seen(c.num_experts, 0);
  std::vector<std::uint32_t> frequencies(c.num_experts, 0);
  std::uint64_t unique_sum = 0;
  std::uint32_t max_unique = 0;
  for (std::uint32_t first = 0; first < rows; first += group_rows) {
    std::fill(seen.begin(), seen.end(), 0);
    const std::uint32_t count = std::min(group_rows, rows - first);
    std::uint32_t unique = 0;
    for (std::uint32_t row = 0; row < count; ++row) {
      for (std::uint32_t route = 0; route < used; ++route) {
        const auto expert =
            expert_ids_host_[static_cast<std::size_t>(first + row) * used +
                             route];
        if (expert < 0 || static_cast<std::uint32_t>(expert) >= c.num_experts) {
          UseScratch(base);
          AssignError(error_msg, "router selected an out-of-range expert ID");
          return false;
        }
        auto& frequency = frequencies[static_cast<std::uint32_t>(expert)];
        if (frequency != std::numeric_limits<std::uint32_t>::max())
          ++frequency;
        if (!seen[static_cast<std::uint32_t>(expert)]) {
          seen[static_cast<std::uint32_t>(expert)] = 1;
          ++unique;
        }
      }
    }
    unique_sum += unique;
    max_unique = std::max(max_unique, unique);
  }

  const double mean_unique = static_cast<double>(unique_sum) / groups;
  const auto estimated_room =
      static_cast<std::uint32_t>(std::ceil(std::max<double>(
          used, mean_unique - static_cast<double>(max_unique) * 0.5)));
  const std::uint32_t room_target =
      std::clamp(std::max(estimated_room, (slots + 1) / 2), used, slots - 1);
  const std::uint32_t desk_capacity = slots - room_target;
  std::vector<std::pair<std::uint32_t, std::int32_t>> ranked;
  ranked.reserve(c.num_experts);
  for (std::uint32_t expert = 0; expert < c.num_experts; ++expert) {
    if (frequencies[expert] != 0)
      ranked.emplace_back(frequencies[expert],
                          static_cast<std::int32_t>(expert));
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& left, const auto& right) {
              return left.first != right.first ? left.first > right.first
                                               : left.second < right.second;
            });
  std::vector<std::int32_t> resident_experts;
  std::vector<std::int32_t> room_group;
  std::vector<std::uint8_t> is_resident(c.num_experts, 0);
  resident_experts.reserve(std::min<std::size_t>(ranked.size(), slots));
  room_group.reserve(ranked.size());
  for (const auto& [frequency, expert] : ranked) {
    (void)frequency;
    // Desk/Room reads this pinned host map directly. The executor's streamed
    // path is driven by one scheduler thread, so it cannot race cache updates.
    if (expert_id_to_slot_host_[static_cast<std::size_t>(layer.layer_index) *
                                    c.num_experts +
                                static_cast<std::uint32_t>(expert)] >= 0) {
      resident_experts.push_back(expert);
      is_resident[static_cast<std::uint32_t>(expert)] = 1;
    } else {
      room_group.push_back(expert);
    }
  }
  const std::size_t desk_keep_count =
      std::min<std::size_t>(desk_capacity, resident_experts.size());
  const std::vector<std::int32_t> desk_keep(
      resident_experts.begin(), resident_experts.begin() + desk_keep_count);
  const std::vector<std::int32_t> desk_release(
      resident_experts.begin() + desk_keep_count, resident_experts.end());
  std::vector<std::int32_t> desk_slots(resident_experts.size());
  if (!RetireLayerRelease(layer.layer_index, true, error_msg)) {
    UseScratch(base);
    return false;
  }
  if (!expert_cache_->PinDesk(layer.layer_index, resident_experts, desk_slots,
                              error_msg, true)) {
    UseScratch(base);
    return false;
  }
  struct DeskLease {
    gufo::storage::ExpertCacheManager* manager;
    std::uint32_t layer;
    const std::vector<std::int32_t>& experts;
    ~DeskLease() { manager->ReleaseDesk(layer, experts); }
  } desk_lease{expert_cache_.get(), layer.layer_index, resident_experts};

  const std::uint32_t room_slots =
      static_cast<std::uint32_t>(slots - desk_keep_count);
  if (room_slots < used) {
    AssignError(error_msg, "Desk/Room leaves too few slots for one token");
    UseScratch(base);
    return false;
  }
  const auto room_plan = PlanDeskRoomPrefetch(
      room_slots, static_cast<std::uint32_t>(room_group.size()), used);
  if (room_plan.compute_slots < used) {
    AssignError(error_msg,
                "Desk/Room prefetch leaves too few slots for one token");
    UseScratch(base);
    return false;
  }
  const std::size_t prefetch_slots = room_plan.prefetch_slots;
  const std::size_t room_compute_slots = room_plan.compute_slots;
  std::vector<std::uint8_t> selected(c.num_experts, 0);
  std::vector<RouteTracePass> route_passes;
  const std::size_t pair_count = static_cast<std::size_t>(rows) * used;
  const auto* group_ids = expert_ids_host_;
  auto* pair_slots = expert_slot_ids_host_;
  UseScratch(base);
  const auto run_pass = [&](std::span<const std::int32_t> pass_experts,
                            std::span<const std::int32_t> pass_routes,
                            std::span<const std::int32_t> prefetch_routes,
                            bool final_pass) {
    if (pass_routes.empty())
      return true;
    std::vector<std::int32_t> resolved_slots(pass_routes.size());
    if (!expert_cache_->Resolve(layer.layer_index, pass_routes, resolved_slots,
                                error_msg, {}, nullptr, true, true, true, rows,
                                true)) {
      std::fill(selected.begin(), selected.end(), 0);
      expert_cache_->Release(layer.layer_index);
      return false;
    }
    route_passes.push_back(
        {0, rows,
         std::vector<std::int32_t>(pass_routes.begin(), pass_routes.end())});
    for (const auto expert : pass_experts)
      selected[static_cast<std::uint32_t>(expert)] = 1;
    // Rows owned by another pass stay -1: RoutedCompact, ExpertCounts and the
    // MMQ id map all skip a negative slot, so every pair is computed by
    // exactly one pass and a later pass cannot overwrite an earlier pass's
    // down rows with another expert's weights.
    std::fill_n(pair_slots, pair_count, -1);
    std::size_t route_index = 0;
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
      const auto expert = group_ids[pair];
      if (!selected[static_cast<std::uint32_t>(expert)])
        continue;
      if (route_index >= resolved_slots.size()) {
        AssignError(error_msg, "Desk/Room route ownership is inconsistent");
        std::fill(selected.begin(), selected.end(), 0);
        (void)hipStreamSynchronize(stream_);
        expert_cache_->Release(layer.layer_index);
        return false;
      }
      const auto slot = resolved_slots[route_index++];
      if (slot < 0 || static_cast<std::uint32_t>(slot) >= slots) {
        AssignError(error_msg, "Desk/Room resolve returned an invalid slot");
        std::fill(selected.begin(), selected.end(), 0);
        (void)hipStreamSynchronize(stream_);
        expert_cache_->Release(layer.layer_index);
        return false;
      }
      pair_slots[pair] = slot;
    }
    std::fill(selected.begin(), selected.end(), 0);
    if (route_index != resolved_slots.size()) {
      AssignError(error_msg, "Desk/Room route ownership is inconsistent");
      expert_cache_->Release(layer.layer_index);
      return false;
    }
    bool ok = Check(hipMemcpyAsync(s_.ids, pair_slots,
                                   pair_count * sizeof(std::int32_t),
                                   hipMemcpyHostToDevice, stream_),
                    "Desk/Room slot IDs upload", error_msg) &&
              MoeExperts(resident_layer, x, out, rows, error_msg, true, true,
                         {}, /*partial_routes=*/true);
    if (ok && prefetch_slots != 0 && !prefetch_routes.empty()) {
      std::string prefetch_error;
      if (!expert_cache_->Prefetch(layer.layer_index, prefetch_routes,
                                   prefetch_slots, &prefetch_error, true,
                                   false)) {
        expert_cache_->FinishPrefetch(layer.layer_index);
      }
    }
    if (ok && final_pass)
      SubmitLookaheadPrefetch(lookahead, true);
    const hipError_t record = hipEventRecord(expert_ids_ready_, stream_);
    const bool drained =
        record == hipSuccess
            ? hipEventSynchronize(expert_ids_ready_) == hipSuccess
            : hipStreamSynchronize(stream_) == hipSuccess;
    expert_cache_->Release(layer.layer_index);
    if (!ok)
      return false;
    if (!drained) {
      AssignError(error_msg, "waiting for whole-chunk expert pass failed");
      return false;
    }
    return true;
  };

  std::vector<std::vector<std::int32_t>> room_passes;
  for (std::size_t room_first = 0; room_first < room_group.size();
       room_first += room_compute_slots) {
    const std::size_t room_count = std::min<std::size_t>(
        room_compute_slots, room_group.size() - room_first);
    room_passes.emplace_back(
        room_group.begin() + static_cast<std::ptrdiff_t>(room_first),
        room_group.begin() +
            static_cast<std::ptrdiff_t>(room_first + room_count));
  }
  std::vector<std::int32_t> room_batch_of(c.num_experts, -1);
  for (std::size_t batch = 0; batch < room_passes.size(); ++batch) {
    for (const auto expert : room_passes[batch])
      room_batch_of[static_cast<std::uint32_t>(expert)] =
          static_cast<std::int32_t>(batch);
  }
  std::vector<std::int32_t> resident_routes;
  resident_routes.reserve(pair_count);
  std::vector<std::vector<std::int32_t>> room_routes(room_passes.size());
  std::vector<std::uint8_t> pair_owners(pair_count, 0);
  for (std::size_t pair = 0; pair < pair_count; ++pair) {
    const auto expert = group_ids[pair];
    const auto expert_index = static_cast<std::uint32_t>(expert);
    if (is_resident[expert_index]) {
      resident_routes.push_back(expert);
    } else {
      const auto batch = room_batch_of[expert_index];
      if (batch < 0) {
        AssignError(error_msg, "routed expert is absent from Desk and Room");
        UseScratch(base);
        return false;
      }
      room_routes[static_cast<std::size_t>(batch)].push_back(expert);
    }
    if (++pair_owners[pair] != 1) {
      AssignError(error_msg, "routed pair has multiple Desk/Room owners");
      UseScratch(base);
      return false;
    }
  }
  std::size_t routed_pairs = resident_routes.size();
  for (const auto& routes : room_routes)
    routed_pairs += routes.size();
  if (routed_pairs != pair_count) {
    AssignError(error_msg, "Desk/Room does not cover every routed pair");
    UseScratch(base);
    return false;
  }

  if (!resident_experts.empty()) {
    const std::span<const std::int32_t> prefetch_first_room =
        room_routes.empty()
            ? std::span<const std::int32_t>{}
            : std::span<const std::int32_t>(room_routes.front());
    if (!run_pass(resident_experts, resident_routes, prefetch_first_room,
                  room_passes.empty())) {
      UseScratch(base);
      return false;
    }
  }
  // The non-kept resident experts have already written all of their routed
  // down_e rows in Pass 0, so their slots become Room capacity now.
  expert_cache_->ReleaseDesk(layer.layer_index, desk_release);
  if (resident_experts.empty() && prefetch_slots != 0 && !room_routes.empty()) {
    std::string prefetch_error;
    if (!expert_cache_->Prefetch(layer.layer_index, room_routes.front(),
                                 prefetch_slots, &prefetch_error, true,
                                 false)) {
      expert_cache_->FinishPrefetch(layer.layer_index);
    }
  }
  for (std::size_t room_index = 0; room_index < room_passes.size();
       ++room_index) {
    const std::span<const std::int32_t> prefetch_next =
        room_index + 1 == room_passes.size()
            ? std::span<const std::int32_t>{}
            : std::span<const std::int32_t>(room_routes[room_index + 1]);
    if (!run_pass(room_passes[room_index], room_routes[room_index],
                  prefetch_next, room_index + 1 == room_passes.size())) {
      UseScratch(base);
      return false;
    }
  }
  UseScratch(base);
  MoeEpilogueRows(out, rows, WmmaExperts(resident_layer, rows));
  const std::array<std::uint32_t, 1> route_windows{rows};
  if (!WriteRouteTrace(
          layer.layer_index, true, rows, used,
          std::span<const std::int32_t>(expert_ids_host_,
                                        static_cast<std::size_t>(rows) * used),
          route_windows, route_passes, desk_keep, resident_experts,
          error_msg)) {
    UseScratch(base);
    return false;
  }
  return true;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative && has_mtp();
  if (mode == core::SessionMode::kSpeculative && !speculative()) {
    AssignError(error_msg,
                "speculative session requires a loaded MTP or DFlash2 drafter");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > context_capacity_) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  // K/V keeps a fixed address for the whole context, backed by pages as
  // positions are written (EnsureKv); the account charges them to the
  // shared state budget (#715), and its margin covers the tile EnsureKv
  // backs past the frontier. Pooled keys are regions backed whole, so
  // checkpoints share their pages like the K/V's.
  const SessionStateLayout layout = DeclareSessionState(mode, max_context);
  s->state_ = gufo::mem::SessionState::Create(layout.state, error_msg);
  if (!s->state_)
    return nullptr;
  const auto& state = *s->state_;
  s->account_ = state.account();
  s->allocated_bytes_ = state.allocated_bytes();
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state = state.data<float>(ids.conv);
      l.state = state.data<float>(ids.state);
    } else {
      auto& at = s->attention_[il];
      at.k_cache = state.data<__half>(ids.k);
      at.v_cache = state.data<__half>(ids.v);
      at.index_k = state.data<float>(ids.index_k);
      at.block_k = state.data<__half>(ids.block_k);
      s->kv_regions_.push_back(state.region(ids.k));
      s->kv_regions_.push_back(state.region(ids.v));
      s->pooled_regions_.push_back(state.region(ids.block_k));
    }
  }
  if (layout.ple_history)
    s->ple_history_ = state.data<float>(*layout.ple_history);
  s->control_ = state.data<Session::Control>(layout.control);
  if (layout.mtp) {
    const auto& ids = *layout.mtp;
    s->mtp_.target_hidden = state.data<float>(layout.mtp_target_hidden);
    s->mtp_.k_cache = state.data<__half>(ids.k);
    s->mtp_.v_cache = state.data<__half>(ids.v);
    s->mtp_.index_k = state.data<float>(ids.index_k);
    s->mtp_.block_k = state.data<__half>(ids.block_k);
    s->mtp_.h = state.data<float>(layout.mtp_h);
    s->mtp_kv_regions_.push_back(state.region(ids.k));
    s->mtp_kv_regions_.push_back(state.region(ids.v));
    s->mtp_pooled_regions_.push_back(state.region(ids.block_k));
    if (layout.mtp_draft_rows) {
      s->mtp_.draft_rows = state.data<std::uint8_t>(*layout.mtp_draft_rows);
      s->mtp_.draft_ids = state.data<std::int32_t>(layout.mtp_draft_ids);
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  // Streamed experts cannot grow rollback scratch later: every session
  // reserves its worst-case rollback rows here, before serving.
  if (options_.streamed_experts && mode == core::SessionMode::kSpeculative &&
      options_.max_speculative > 1 &&
      !EnsureRollback(*s, options_.max_speculative - 1, error_msg,
                      /*reserve_streamed=*/true)) {
    return nullptr;
  }
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > speculative::kDraftVocabExtraRows ||
      ids.size() > speculative::kDraftVocabExtraRows - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->draft_source();
  const std::size_t row_bytes = model_->output_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(hipMemcpyAsync(session.mtp_.draft_rows + (first + i) * row_bytes,
                              static_cast<const std::uint8_t*>(output.data) +
                                  static_cast<std::size_t>(ids[i]) * row_bytes,
                              row_bytes, hipMemcpyDeviceToDevice, stream_),
               "draft table row", error_msg) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > speculative::kDraftVocabExtraRows) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  return first == speculative::kDraftVocabExtraRows ||
         Check(hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                              (speculative::kDraftVocabExtraRows - first) *
                                  sizeof(std::int32_t),
                              stream_),
               "draft table clear", error_msg);
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->draft_source();
  table.data = session.mtp_.draft_rows;
  table.rows = speculative::kDraftVocabExtraRows;
  return table;
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, bool use_sketch,
                           std::string* error_msg) const {
  const auto& prefix = model_->draft_output();
  const auto& sketch = model_->draft_sketch();
  if (use_sketch && sketch.codes != nullptr && prefix.type == GgmlType::kQ4_K &&
      prefix.format_state == nullptr) {
    // Exact logits for the rows that can hold the argmax, sketch logits for
    // the rest (DeviceModel::SetDraftVocab): the argmax is the dense head's,
    // and the confidence gate sums sketch terms for the tail (0.2% of
    // measured gate decisions differed from the dense head's).
    Q8Input q;
    if (!Quantize(x, 1, prefix.cols, &q, error_msg))
      return false;
    if (qwen4exp_mmq_q4_K_sketch_vec_preq(
            sketch.codes, sketch.scales, sketch.row_scales, prefix.data, q.data,
            logits, sketch.counters, static_cast<int>(prefix.rows),
            static_cast<int>(prefix.cols), kDraftSketchMargin, stream_) != 0) {
      AssignError(error_msg, "Q4_K draft head sketch failed");
      return false;
    }
  } else if (!Dense(prefix, x, logits, 1, error_msg)) {
    return false;
  }
  if (!Dense(DraftTable(session), x, logits + prefix.rows, 1, error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  speculative::kDraftVocabExtraRows, stream_);
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg,
                              bool reserve_streamed) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (options_.streamed_experts && !reserve_streamed) {
    AssignError(error_msg,
                "session rollback depth exceeds its load-time reservation");
    return false;
  }
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return UploadRollbackTable(session, error_msg);
}

bool Executor::AllocateGdnRing(Session& session, std::string* error_msg) const {
  const auto& c = config();
  const std::size_t ring =
      kGdnChainSlots * GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
  std::size_t layers = 0;
  for (const auto& l : session.linear_)
    layers += l.state != nullptr ? 1 : 0;
  float* allocation = nullptr;
  if (!Check(hip::AllocateDevice(&allocation, layers * ring * sizeof(float)),
             "recurrent chain allocation", error_msg))
    return false;
  session.ring_allocation_ = allocation;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    l.ring = allocation;
    allocation += ring;
  }
  return true;
}

bool Executor::UploadRollbackTable(Session& session,
                                   std::string* error_msg) const {
  // The rows' addresses for GdnPending, which captured graphs read at run
  // time: a graph recorded before these rows existed still finds them.
  const auto& c = config();
  if (session.rollback_table_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &session.rollback_table_,
                 2 * std::size_t{c.num_layers} * sizeof(RollbackRows)),
             "rollback table", error_msg))
    return false;
  std::vector<RollbackRows> table(2 * std::size_t{c.num_layers});
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    table[il] = session.linear_[il].state_snapshots;
    table[c.num_layers + il] = session.linear_[il].conv_snapshots;
  }
  return Check(hipMemcpyAsync(session.rollback_table_, table.data(),
                              table.size() * sizeof(RollbackRows),
                              hipMemcpyHostToDevice, stream_),
               "rollback table", error_msg) &&
         Check(hipStreamSynchronize(stream_), "rollback table", error_msg);
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il))
      continue;
    floats += conv * (kRows + 1) + full;
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (wide_controls_ == nullptr &&
      !Check(hip::AllocateDevice(&wide_controls_, std::size_t{kWideRows / 8} *
                                                      sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  while (wide_segments_.size() < segments) {
    const std::size_t floats = WideSegmentFloats();
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, floats * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    seg.conv.resize(c.num_layers);
    seg.state.resize(c.num_layers);
    seg.conv_start.resize(c.num_layers, nullptr);
    seg.state_start.resize(c.num_layers, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      seg.state_start[il] = next;
      next += full;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

bool Executor::EnsureKv(Session& session, std::uint32_t trunk_end,
                        std::uint32_t mtp_end, std::string* error) const {
  const auto ensure = [&](const auto& regions, std::size_t end) {
    for (const auto& region : regions) {
      if (!region->Ensure(end + kKvTileRows, error))
        return false;
      region->MapAhead(end + kKvAheadRows);
    }
    return true;
  };
  // Pooled keys stay backed whole; a restore can leave pages to map again.
  const auto whole = [&](const auto& regions) {
    return std::ranges::all_of(regions, [&](const auto& region) {
      return region->Ensure(region->shape().rows, error);
    });
  };
  return ensure(session.kv_regions_, trunk_end) &&
         ensure(session.mtp_kv_regions_, mtp_end) &&
         whole(session.pooled_regions_) && whole(session.mtp_pooled_regions_);
}

void Executor::MapKvAhead(Session& session, std::uint32_t trunk_end,
                          std::uint32_t mtp_end) const {
  for (const auto& region : session.kv_regions_)
    region->MapAhead(trunk_end + kKvAheadRows);
  for (const auto& region : session.mtp_kv_regions_)
    region->MapAhead(mtp_end + kKvAheadRows);
}

bool Executor::UnshareKv(Session& session, bool draft, std::uint32_t first,
                         std::uint32_t end, std::uint32_t kept,
                         std::uint32_t first_block, std::uint32_t end_block,
                         std::uint32_t kept_block, std::string* error) const {
  for (const auto& region :
       draft ? session.mtp_kv_regions_ : session.kv_regions_)
    if (!region->PrepareWrite(first, end, kept, error))
      return false;
  for (const auto& region :
       draft ? session.mtp_pooled_regions_ : session.pooled_regions_)
    if (!region->PrepareWrite(first_block, end_block, kept_block, error))
      return false;
  // Replaced pages reach the device, and get their copies, only now: one
  // barrier for every buffer. Two atomic reads when nothing was replaced.
  const auto& regions = draft ? session.mtp_kv_regions_ : session.kv_regions_;
  return regions.empty() || regions.front()->SettleRemaps(error);
}

Executor::SessionStateLayout Executor::DeclareSessionState(
    core::SessionMode mode, std::uint32_t max_context) const {
  const Config& c = config();
  SessionStateLayout layout(kKvTileRows);
  auto& state = layout.state;
  const std::size_t kv_row = c.AttentionKvDim() * sizeof(__half);
  const std::size_t index_bytes =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
      c.indexer_head_dim * sizeof(float);
  // Before sparse attention starts, pooling can lag by indexer_top_k rows
  // (the raw ring, index_k). Afterwards only an incomplete block precedes
  // the current batch; completed block keys stay in block_k, one row per
  // compressed block.
  const gufo::mem::RegionShape pooled{
      .row_bytes = c.indexer_head_dim * sizeof(__half),
      .rows = std::size_t{max_context} / c.compress_ratio + 1};
  const auto attention = [&] {
    SessionStateLayout::Layer ids;
    ids.k = state.Context({.row_bytes = kv_row, .rows = max_context});
    ids.v = state.Context({.row_bytes = kv_row, .rows = max_context});
    ids.index_k = state.Fixed(index_bytes);
    ids.block_k = state.Whole(pooled);
    return ids;
  };
  layout.layers.resize(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      ids.conv = state.Fixed(std::size_t{c.ssm_conv_kernel - 1} *
                             c.SsmConvChannels() * sizeof(float));
      ids.state = state.Fixed(std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim *
                              c.ssm_head_dim * sizeof(float));
    } else {
      ids = attention();
    }
  }
  if (c.ple_layer >= 0)
    layout.ple_history = state.Fixed(std::size_t{c.PleConvHistory()} *
                                     c.HcDim() * sizeof(float));
  layout.control = state.Fixed(sizeof(Session::Control));
  if (mode == core::SessionMode::kSpeculative) {
    // Wide copy verification keeps every verified trunk hidden row for the
    // draft catch-up (target_hidden); h is the draft block's own row.
    layout.mtp_target_hidden = state.Fixed(
        std::size_t{std::max(options_.max_speculative, max_copy_rows())} *
        c.HcDim() * sizeof(float));
    layout.mtp = attention();
    layout.mtp_h = state.Fixed(std::size_t{c.HcDim()} * sizeof(float));
    if (!model_->draft_output().empty()) {
      layout.mtp_draft_rows =
          state.Fixed(std::size_t{speculative::kDraftVocabExtraRows} *
                          model_->output_row_bytes() +
                      4096);
      layout.mtp_draft_ids =
          state.Fixed(std::size_t{speculative::kDraftVocabExtraRows} *
                      sizeof(std::int32_t));
    }
  }
  return layout;
}

std::size_t Executor::RollbackBytes(std::uint32_t depth) const noexcept {
  if (depth == 0)
    return 0;
  const auto& c = config();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t rollback_state =
      state + (depth - 1) * GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                                 c.ssm_num_v_heads,
                                                 c.ssm_head_dim);
  return ((linear * conv + ple) * depth + linear * rollback_state) *
         sizeof(float);
}

std::size_t Executor::DemandMappedBytes(core::SessionMode mode,
                                        std::uint32_t max_context) const {
  if (!gufo::mem::DemandMapped())
    return 0;
  return DeclareSessionState(mode, max_context)
      .state.ContextBytes(gufo::mem::StateBytes::kPages);
}

std::size_t Executor::SessionBytes(core::SessionMode mode,
                                   std::uint32_t max_context,
                                   std::uint32_t rollback_depth) const {
  const auto count = gufo::mem::DemandMapped() ? gufo::mem::StateBytes::kPages
                                               : gufo::mem::StateBytes::kSize;
  return DeclareSessionState(mode, max_context).state.Bytes(count) +
         RollbackBytes(rollback_depth) + GdnRingBytes();
}

std::size_t Executor::GdnRingBytes() const noexcept {
  const auto& c = config();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  return linear * kGdnChainSlots *
         GdnRollbackRowFloats(1, c.ssm_num_k_heads, c.ssm_num_v_heads,
                              c.ssm_head_dim) *
         sizeof(float);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  const auto linear = c.num_layers - c.num_layers / c.full_attention_interval;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const auto ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes = (linear * (conv + state) + ple) * sizeof(float);
  // Slot 0 holds a pass's first in-pass checkpoint. A pass with more takes
  // the others only while it runs (ReleasePassCheckpointStorage).
  if (!checkpoint_storage_[0]) {
    bytes +=
        mutable_bytes + (has_mtp() ? std::size_t{options_.max_speculative} *
                                         c.HcDim() * sizeof(float)
                                   : 0);
  }
  // Rollback rows of a wide copy verification's later segments.
  const std::size_t wide_segments = max_copy_rows() / 8;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

std::size_t Executor::ScratchBytes() const noexcept {
  return qfn_workspace_bytes_ > std::numeric_limits<std::size_t>::max() -
                                    scratch_allocated_bytes_
             ? std::numeric_limits<std::size_t>::max()
             : scratch_allocated_bytes_ + qfn_workspace_bytes_;
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};  // a cancelled pass may have left one
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (qwen4exp_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                                 static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

float Executor::YarnLevelFor(std::size_t end_position) const noexcept {
  if (!dynamic_yarn_ || yarn_max_.original_context == 0) {
    return 1.0F;
  }
  if (end_position <= yarn_max_.original_context) {
    return 1.0F;
  }
  const std::size_t native = yarn_max_.original_context;
  const float level = static_cast<float>((end_position + native - 1) / native);
  return std::min(level, yarn_max_.factor);
}

bool Executor::SetYarnFactor(Session& s, float factor, std::string* error_msg) {
  if (!dynamic_yarn_ || factor == s.yarn_factor_) {
    return true;
  }
  const Config& c = config();
  YarnRope to{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    to = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  const YarnRope from = s.yarn_rope_;
  // Re-rotation rewrites rows that readers may still hold: retained snapshots
  // and the rows the cache borrowed or is copying out.
  s.PreserveSnapshots(0, 0);
  if (s.continuation_hooks_) {
    s.continuation_hooks_->BeforeRewrite(false, 0, s.position_, 0, s.blocks_);
    s.continuation_hooks_->BeforeRewrite(true, 0, s.mtp_.position, 0,
                                         s.mtp_.blocks);
  }
  // A prefill checkpoint over these rows is consumed before the next
  // forward, which this precedes.
  for (auto& a : s.attention_) {
    if (a.k_cache != nullptr && s.position_ != 0)
      RerotateKeys(a.k_cache, a.k_cache, 0, s.position_, c.num_kv_heads,
                   c.head_dim, c.rotary_dim, 1, c.rope_theta, a.rope, from, to,
                   stream_);
    if (a.block_k != nullptr && s.blocks_ != 0 && c.compress_ratio != 0)
      RerotateKeys(a.block_k, a.block_k, 0, s.blocks_, 1, c.indexer_head_dim,
                   c.rotary_dim, c.compress_ratio, c.rope_theta, a.rope, from,
                   to, stream_);
  }
  const auto* mtp_rope = s.vision_input_.rope();
  if (s.mtp_.k_cache != nullptr && s.mtp_.position != 0)
    RerotateKeys(s.mtp_.k_cache, s.mtp_.k_cache, 0, s.mtp_.position,
                 c.num_kv_heads, c.head_dim, c.rotary_dim, 1, c.rope_theta,
                 mtp_rope, from, to, stream_);
  if (s.mtp_.block_k != nullptr && s.mtp_.blocks != 0 && c.compress_ratio != 0)
    RerotateKeys(s.mtp_.block_k, s.mtp_.block_k, 0, s.mtp_.blocks, 1,
                 c.indexer_head_dim, c.rotary_dim, c.compress_ratio,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (hipStreamSynchronize(stream_) != hipSuccess ||
      hipGetLastError() != hipSuccess) {
    AssignError(error_msg, "dynamic YaRN re-rotation failed");
    return false;
  }
  // Captured decode graphs carry the old constants by value.
  for (auto& [key, exec] : s.graphs_)
    (void)hipGraphExecDestroy(exec);
  s.graphs_.clear();
  s.yarn_factor_ = factor;
  s.yarn_rope_ = to;
  UseYarn(s);
  return true;
}

void Executor::CopyNativeKeys(const Session& s, const __half* rows,
                              std::uint32_t first, std::uint32_t count,
                              bool pooled, const qwen::vision::DeviceRope* rope,
                              __half* destination, hipStream_t stream) const {
  const Config& c = config();
  const auto heads = pooled ? 1U : c.num_kv_heads;
  const auto dim = pooled ? c.indexer_head_dim : c.head_dim;
  RerotateKeys(rows + std::size_t{first} * heads * dim, destination, first,
               count, heads, dim, c.rotary_dim, pooled ? c.compress_ratio : 1,
               c.rope_theta, rope, s.yarn_rope_, YarnRope{}, stream);
}

void Executor::AdoptYarnFactor(Session& s, float factor) {
  if (!dynamic_yarn_)
    return;
  const Config& c = config();
  YarnRope rope{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    rope = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  if (factor != s.yarn_factor_) {
    for (auto& [key, exec] : s.graphs_)
      (void)hipGraphExecDestroy(exec);
    s.graphs_.clear();
  }
  s.yarn_factor_ = factor;
  s.yarn_rope_ = rope;
  UseYarn(s);
}

}  // namespace gufo::models::qwen4exp::rocm
