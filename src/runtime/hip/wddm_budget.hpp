#ifndef GUFO_CORE_HIP_WDDM_BUDGET_HPP_
#define GUFO_CORE_HIP_WDDM_BUDGET_HPP_

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>

#include "src/platform/os/gpu_budget.hpp"
#include "src/runtime/hip/admission_memory.hpp"

namespace gufo::hip {

namespace detail {

/// True when `status` is hipSuccess. A failure clears the sticky error so
/// later calls do not see it.
[[nodiscard]] inline bool HipSucceeded(hipError_t status) {
  if (status == hipSuccess)
    return true;
  (void)hipGetLastError();
  return false;
}

/// The OS video-memory budget of the current device from DXGI. Returns nullopt
/// on hosts without such a budget (Linux).
[[nodiscard]] inline std::optional<platform::GpuLocalBudget>
QueryDeviceLocalBudget(bool require_integrated = true) {
  int device = 0;
  int integrated = 0;
  hipDeviceProp_t properties{};
  if (!HipSucceeded(hipGetDevice(&device)) ||
      !HipSucceeded(hipGetDeviceProperties(&properties, device)) ||
      (require_integrated &&
       (!HipSucceeded(hipDeviceGetAttribute(
            &integrated, hipDeviceAttributeIntegrated, device)) ||
        integrated != 1))) {
    return std::nullopt;
  }
  const std::string_view gcn_arch_name(
      properties.gcnArchName,
      strnlen(properties.gcnArchName, sizeof(properties.gcnArchName)));
  const auto node =
      DxgiNodeFromMask(properties.luidDeviceNodeMask, gcn_arch_name);
  if (!node.has_value())
    return std::nullopt;
  std::array<std::uint8_t, 8> luid{};
  static_assert(sizeof(luid) == sizeof(properties.luid));
  std::memcpy(luid.data(), properties.luid, luid.size());
  return platform::QueryGpuLocalBudget(luid, *node);
}

}  // namespace detail

/// Whether the current device is managed by an OS local-memory budget (WDDM).
/// DXGI is queried through the platform leaf, so Linux reports false without
/// any OS conditional in callers.
[[nodiscard]] inline bool DeviceUsesWddmBudget() {
  return detail::QueryDeviceLocalBudget(false).has_value();
}

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_WDDM_BUDGET_HPP_
