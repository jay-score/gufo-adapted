#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_SHADOW_PREFETCH_POLICY_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_SHADOW_PREFETCH_POLICY_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::qwen38_flash_next {

inline constexpr std::uint32_t kShadowCandidateCap = 2;
inline constexpr std::uint32_t kShadowMaxExperts = 512;

struct ShadowCandidates {
  std::array<std::int32_t, kShadowCandidateCap> experts{};
  std::uint8_t count{0};
};

struct ShadowCandidateStats {
  std::uint64_t queued{0};
  std::uint64_t skipped_cooldown{0};
  std::uint64_t skipped_rank{0};
};

/// CPU-only candidate selection for Option B shadow prefetch. Raw IDs are the
/// router's unbiased top-k; selected IDs may include the production residency
/// bonus. Candidates are only non-resident experts suppressed by that bonus.
/// This class never routes a token or touches expert weights.
class ShadowCandidateTracker {
public:
  ShadowCandidateTracker() = default;
  ShadowCandidateTracker(std::size_t layers, std::uint32_t streak,
                         std::uint32_t max_rank)
      : streak_(streak), max_rank_(max_rank) {
    // Disabled means no candidate storage and no work, not merely no submits.
    if (enabled())
      last_pass_.resize(layers);
  }

  [[nodiscard]] bool enabled() const noexcept { return streak_ != 0; }
  [[nodiscard]] std::size_t layers() const noexcept {
    return last_pass_.size();
  }
  [[nodiscard]] const ShadowCandidateStats& stats() const noexcept {
    return stats_;
  }

  /// Records one decode pass of one layer. `selected` and `raw` each contain
  /// rows * used IDs; slot_map contains a non-negative slot for resident
  /// experts and -1 otherwise. Candidates are ordered by their best raw rank,
  /// then expert ID. A candidate waits one full pass before it is eligible
  /// again; layer wraparound uses the same monotonically increasing pass ID.
  [[nodiscard]] ShadowCandidates Record(std::uint32_t layer, std::uint64_t pass,
                                        std::uint32_t rows, std::uint32_t used,
                                        std::span<const std::int32_t> selected,
                                        std::span<const std::int32_t> raw,
                                        std::span<const std::int32_t> slot_map,
                                        std::uint32_t num_experts,
                                        bool prefill = false) noexcept {
    ShadowCandidates out;
    if (!enabled() || prefill || pass == 0 || layer >= last_pass_.size() ||
        rows == 0 || used == 0 || num_experts == 0 ||
        num_experts > kShadowMaxExperts ||
        selected.size() != static_cast<std::size_t>(rows) * used ||
        raw.size() != selected.size() || slot_map.size() < num_experts) {
      return out;
    }

    std::array<std::uint8_t, kShadowMaxExperts> row_hits{};
    std::array<std::uint8_t, kShadowMaxExperts> rank_best;
    rank_best.fill(0xFF);
    for (std::uint32_t row = 0; row < rows; ++row) {
      const auto* selected_row = selected.data() + row * used;
      const auto* raw_row = raw.data() + row * used;
      for (std::uint32_t slot = 0; slot < used; ++slot) {
        const std::int32_t expert_id = raw_row[slot];
        if (expert_id < 0 ||
            static_cast<std::uint32_t>(expert_id) >= num_experts)
          continue;
        bool suppressed = true;
        for (std::uint32_t selected_slot = 0; selected_slot < used;
             ++selected_slot) {
          if (selected_row[selected_slot] == expert_id) {
            suppressed = false;
            break;
          }
        }
        if (!suppressed)
          continue;
        const auto expert = static_cast<std::size_t>(expert_id);
        if (row_hits[expert] != 0xFF)
          ++row_hits[expert];
        if (slot < rank_best[expert])
          rank_best[expert] = static_cast<std::uint8_t>(slot);
      }
    }

    // Best rank first, lowest expert ID as the deterministic tie-break. Stop
    // at the small queue cap; cooldown skips do not consume a queue position.
    for (std::uint32_t rank = 0;
         rank <= max_rank_ && out.count < kShadowCandidateCap; ++rank) {
      for (std::uint32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
        const auto expert = static_cast<std::size_t>(expert_id);
        if (row_hits[expert] < streak_ || rank_best[expert] != rank ||
            slot_map[expert_id] >= 0) {
          continue;
        }
        auto& last = last_pass_[layer][expert];
        if (last != 0 && pass - last < 2) {
          ++stats_.skipped_cooldown;
          continue;
        }
        out.experts[out.count++] = static_cast<std::int32_t>(expert_id);
        last = pass;
        ++stats_.queued;
        break;  // one candidate per raw rank, as in the calibrated Option B
      }
    }
    for (std::uint32_t expert = 0; expert < num_experts; ++expert) {
      if (row_hits[expert] >= streak_ && rank_best[expert] > max_rank_ &&
          slot_map[expert] < 0) {
        ++stats_.skipped_rank;
      }
    }
    return out;
  }

private:
  std::uint32_t streak_{0};
  std::uint32_t max_rank_{1};
  std::vector<std::array<std::uint64_t, kShadowMaxExperts>> last_pass_;
  ShadowCandidateStats stats_;
};

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_SHADOW_PREFETCH_POLICY_HPP_
