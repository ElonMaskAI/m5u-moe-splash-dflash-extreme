#pragma once

#include "metal/abi/ExecutionGeometry.h"

// A batched kernel reaches per-lane tensors through its dispatch's address
// table (ops::laneAddressTable -> CommandGraph::addresses), packed by group
// in lane order: group `group_index`, lane `lane` at
// `group_index * SPLASH_MAXIMUM_BATCH_WIDTH + lane`.
template <typename T>
inline device T *splash_lane_ptr(constant ulong *lane_addrs, uint group_index, uint lane) {
  return reinterpret_cast<device T *>(lane_addrs[group_index * SPLASH_MAXIMUM_BATCH_WIDTH + lane]);
}

template <typename T>
inline device const T *splash_lane_const_ptr(constant ulong *lane_addrs, uint group_index, uint lane) {
  return reinterpret_cast<device const T *>(lane_addrs[group_index * SPLASH_MAXIMUM_BATCH_WIDTH + lane]);
}
