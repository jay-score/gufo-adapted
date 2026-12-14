#ifndef GUFO_STORAGE_ARENA_MODE_HPP_
#define GUFO_STORAGE_ARENA_MODE_HPP_

#include <optional>
#include <string_view>

namespace gufo::storage {

/// Where packed routed-expert slots live.
enum class ArenaMode {
  kAuto,
  kHostMapped,
  kDevice,
};

/// Canonical CLI spellings: auto, host, or device.
[[nodiscard]] inline std::optional<ArenaMode> ParseArenaMode(
    std::string_view name) noexcept {
  if (name == "auto")
    return ArenaMode::kAuto;
  if (name == "host")
    return ArenaMode::kHostMapped;
  if (name == "device")
    return ArenaMode::kDevice;
  return std::nullopt;
}

[[nodiscard]] constexpr std::string_view ArenaModeName(
    ArenaMode mode) noexcept {
  switch (mode) {
    case ArenaMode::kAuto:
      return "auto";
    case ArenaMode::kHostMapped:
      return "host";
    case ArenaMode::kDevice:
      return "device";
  }
  return "unknown";
}

/// Resolves kAuto to the active platform's arena backend.
[[nodiscard]] ArenaMode ResolveArenaMode(ArenaMode mode) noexcept;

}  // namespace gufo::storage

#endif  // GUFO_STORAGE_ARENA_MODE_HPP_
