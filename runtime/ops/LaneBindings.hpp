#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/CommandGraph.hpp"

#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::ops {

// Builds a dispatch address table (CommandGraph::addresses) for one or more
// per-lane buffer groups, each padded to SPLASH_MAXIMUM_BATCH_WIDTH slots with
// lane 0's buffer so kernels index `group * SPLASH_MAXIMUM_BATCH_WIDTH + lane`.
inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::initializer_list<std::span<const metal::MetalBuffer>> groups) {
  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(groups.size() * SPLASH_MAXIMUM_BATCH_WIDTH);
  for (const auto group : groups) {
    if (group.empty() || group.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
      throw std::invalid_argument("lane bindings must name 1 to every lane");
    for (size_t lane = 0; lane < SPLASH_MAXIMUM_BATCH_WIDTH; ++lane)
      table->push_back(group[lane < group.size() ? lane : 0]);
  }
  return table;
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::span<const metal::MetalBuffer> g0) {
  return laneAddressTable({g0});
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::span<const metal::MetalBuffer> g0, std::span<const metal::MetalBuffer> g1) {
  return laneAddressTable({g0, g1});
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::span<const metal::MetalBuffer> g0, std::span<const metal::MetalBuffer> g1,
                 std::span<const metal::MetalBuffer> g2) {
  return laneAddressTable({g0, g1, g2});
}

} // namespace splash::ops
