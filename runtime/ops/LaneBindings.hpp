#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/CommandGraph.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::ops {

namespace detail {

struct LaneAddressTableCache {
  static constexpr size_t kCapacity = 32;

  struct Entry {
    size_t size = 0;
    std::weak_ptr<const std::vector<metal::MetalBuffer>> table;
  };

  std::array<Entry, kCapacity> entries{};
  size_t nextSlot = 0;
};

} // namespace detail

// Builds a dispatch address table (CommandGraph::addresses) for one or more
// per-lane buffer groups, each padded to SPLASH_MAXIMUM_BATCH_WIDTH slots with
// lane 0's buffer so kernels index `group * SPLASH_MAXIMUM_BATCH_WIDTH + lane`.
//
// Deduplicates identical tables within the active command via a thread-local
// weak_ptr ring: CommandGraph owns the strong shared_ptr while building and
// submitting the command, so repeated layers reuse the same shared_ptr (zero
// heap allocations and pointer-identity hits in MetalBackend::addressTableCache_
// and CommandGraph table deduplication) without retaining any MetalBuffer past
// command completion.
inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::initializer_list<std::span<const metal::MetalBuffer>> groups) {
  for (const auto group : groups) {
    if (group.empty() || group.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
      throw std::invalid_argument("lane bindings must name 1 to every lane");
  }

  const size_t total = groups.size() * SPLASH_MAXIMUM_BATCH_WIDTH;
  if (total == 0) return std::make_shared<std::vector<metal::MetalBuffer>>();

  thread_local detail::LaneAddressTableCache cache;
  size_t freeSlot = detail::LaneAddressTableCache::kCapacity;

  for (size_t slot = 0; slot < detail::LaneAddressTableCache::kCapacity; ++slot) {
    auto &entry = cache.entries[slot];
    if (entry.size == 0 || entry.table.expired()) {
      entry.size = 0;
      entry.table.reset();
      if (freeSlot == detail::LaneAddressTableCache::kCapacity) freeSlot = slot;
      continue;
    }
    if (entry.size != total) continue;

    auto candidate = entry.table.lock();
    if (!candidate) {
      entry.size = 0;
      entry.table.reset();
      if (freeSlot == detail::LaneAddressTableCache::kCapacity) freeSlot = slot;
      continue;
    }

    bool matches = true;
    size_t index = 0;
    for (const auto group : groups) {
      for (size_t lane = 0; lane < SPLASH_MAXIMUM_BATCH_WIDTH; ++lane, ++index) {
        if (!(*candidate)[index].sameView(group[lane < group.size() ? lane : 0])) {
          matches = false;
          break;
        }
      }
      if (!matches) break;
    }
    if (matches) return candidate;
  }

  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(total);
  for (const auto group : groups) {
    for (size_t lane = 0; lane < SPLASH_MAXIMUM_BATCH_WIDTH; ++lane)
      table->push_back(group[lane < group.size() ? lane : 0]);
  }

  const size_t targetSlot = (freeSlot < detail::LaneAddressTableCache::kCapacity)
                                ? freeSlot
                                : cache.nextSlot;
  if (freeSlot == detail::LaneAddressTableCache::kCapacity) {
    cache.nextSlot = (cache.nextSlot + 1) % detail::LaneAddressTableCache::kCapacity;
  }
  cache.entries[targetSlot].size = total;
  cache.entries[targetSlot].table = table;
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
