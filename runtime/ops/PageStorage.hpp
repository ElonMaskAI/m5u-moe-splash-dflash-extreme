#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::kv {

// Storage for paged KV in extents: ordinary shared Metal buffers of
// extentPages pages each, which KvPool alone allocates and releases: its
// runway when it is built, then an extent when it needs one of its pages.
// An extent whose pages are all free stays allocated until a reclaim pass
// between commands releases it (the memory ledger taking the cache's units,
// engine::Cache); the cleanup after startup warmup keeps one. Inside an
// extent each of a page's slots (Layout::pageSlots) has a region that holds
// the keys of all its pages, then their key scales, values and value scales
// (abi/KvExtent.h). A layer sits in its slot (Layout::slot) on the page of
// its block that holds it (Layout::blockPage): every layer's on the block's
// one page without a window; with one, the layers no window bounds on the
// base page and the windowed ones on the window unit's pages, in the order
// Layout::region gives them. With a block index, the index plane
// follows them: per layer a region of every page's pooled keys
// (indexOffset). An extent holds pages of one form: a Full extent all of
// that, an Index extent only the index plane (kv::PageForm). Kernels reach a
// page through its entries in a GPU table, so extents are allocated
// metal::BufferReach::Addressed, and each table names the extents its
// entries reach as it is written (metal::MetalBackend::setTableReach): a
// command makes resident only the extents its tables reach, on the encoders
// that read them, so an extent only the cache holds costs commands nothing.
// The host reaches the same bytes through the page's spans(). Active
// requests may overwrite slots at or beyond their logical commit index.
// Cached KV blocks reference only fully committed pages, which are
// immutable while shared.
class PageStorage final : public ExtentStorage {
public:
  // pageCount must be a whole number of extents of extentPages pages, a
  // whole number of the layout's alignment units (Layout::extentPagesFor).
  PageStorage(metal::MetalBackend &backend,
              metal::AllocationAdmission admitAllocation,
              Layout layout,
              uint32_t pageCount,
              uint32_t extentPages);

  PageStorage(const PageStorage &) = delete;
  PageStorage &operator=(const PageStorage &) = delete;

  [[nodiscard]] uint32_t pageCount() const noexcept override {
    return pageCount_;
  }
  [[nodiscard]] uint64_t bytesPerPage(PageForm form = PageForm::Full) const noexcept override {
    return layout_.bytesPerModelPage(form);
  }
  [[nodiscard]] Layout layout() const noexcept { return layout_; }
  [[nodiscard]] uint32_t extentPages() const noexcept override {
    return extentPages_;
  }
  [[nodiscard]] uint64_t extentBytes(PageForm form = PageForm::Full) const noexcept {
    return uint64_t{extentPages_} * layout_.bytesPerModelPage(form);
  }
  // The bytes of the extents that hold memory now: a measurement of the
  // buffers, which KvPool's record of its extents must match.
  [[nodiscard]] uint64_t actualAllocatedBytes() const noexcept;
  [[nodiscard]] bool isAllocated(uint32_t page) const;
  // std::out_of_range for an extent past the pool; std::invalid_argument for
  // Index pages of a layout that cannot spill (Layout::spillable). Under the
  // storage's admission, or under `admit`.
  [[nodiscard]] metal::AllocationResult allocateExtent(uint32_t extent,
                                                       PageForm form = PageForm::Full) override;
  [[nodiscard]] metal::AllocationResult allocateExtent(uint32_t extent, PageForm form,
                                                       const metal::AllocationAdmission &admit);
  // The caller must prove that no active, prefix, reserved, or in-flight
  // reference remains anywhere in this extent. std::out_of_range for an
  // extent past the pool. KvPool never releases an extent that holds a page
  // a request or the cache holds; GPU page tables rely on it (Runtime's
  // PageTableBinding).
  void releaseExtent(uint32_t extent) override;
  // Copies what both pages hold: all of spans() between pages of one form,
  // and indexSpans() between an Index page and a Full one.
  // std::out_of_range for a page past the pool.
  void copyPages(std::span<const PageCopy> copies) override;
  // Zeroes everything each page holds (spans()). std::out_of_range for a
  // page past the pool; std::logic_error while a command is in flight or for
  // an unallocated extent.
  void clearPages(std::span<const uint32_t> pages) override;
  // Where each attention layer's K/V region sits in every extent, its slot's
  // region, by layer: a kernel reaches it through the table of the block
  // page that holds the layer (Layout::blockPage).
  [[nodiscard]] std::span<const SplashKvLayer> layers() const noexcept {
    return layers_;
  }
  // Where a layer's index region (Layout::indexDimension), the pooled keys of
  // every page, sits in every extent's index plane, in bytes: what an index
  // table's entries reach (writeIndexEntries), layer times indexLayerBytes().
  // std::out_of_range without an index or for a layer past the layout.
  [[nodiscard]] uint32_t indexOffset(uint32_t layer) const;
  // The bytes of one layer's index region in an extent's index plane, which
  // the regions fill in layer order; zero without an index.
  [[nodiscard]] uint32_t indexLayerBytes() const noexcept;

  // What the page holds: its extent's form. std::logic_error for a page
  // whose extent is not allocated.
  [[nodiscard]] PageForm form(uint32_t page) const;

  // Half-open contiguous range [begin, end) of KV extents.
  struct ExtentRange final {
    uint32_t begin = 0;
    uint32_t end = 0;
    bool operator==(const ExtentRange &) const = default;
  };

  // Cached coalesced extent reach for incremental PageStorage::writeEntries /
  // writeIndexEntries appends across page-table revisions.
  struct TableReach final {
    size_t entries = 0;
    std::vector<ExtentRange> ranges;
    const void *storage = nullptr;
    uint64_t epoch = 0;
    const void *tableContents = nullptr;
    uint64_t tableBytes = 0;
    bool index = false;

    void reset() noexcept {
      entries = 0;
      ranges.clear();
      storage = nullptr;
      epoch = 0;
      tableContents = nullptr;
      tableBytes = 0;
      index = false;
    }

    [[nodiscard]] bool containsExtent(uint32_t extent) const noexcept {
      const auto it = std::lower_bound(
          ranges.begin(), ranges.end(), extent,
          [](const ExtentRange &range, uint32_t target) { return range.end <= target; });
      return it != ranges.end() && it->begin <= extent;
    }

    // Inserts `extent` into sorted coalesced `ranges`, returning true when
    // the extent set changed.
    bool insertExtent(uint32_t extent) {
      const auto it = std::lower_bound(
          ranges.begin(), ranges.end(), extent,
          [](const ExtentRange &range, uint32_t target) { return range.end <= target; });
      if (it != ranges.end() && it->begin <= extent) return false;
      const bool touchesPrev = it != ranges.begin() && std::prev(it)->end == extent;
      const bool touchesNext = it != ranges.end() && extent + 1 == it->begin;
      if (touchesPrev) {
        const auto prev = std::prev(it);
        if (touchesNext) {
          prev->end = it->end;
          ranges.erase(it);
        } else {
          prev->end = extent + 1;
        }
        return true;
      }
      if (touchesNext) {
        it->begin = extent;
        return true;
      }
      ranges.insert(it, {extent, extent + 1});
      return true;
    }
  };

  // Shared core for PageStorage::writeTable and CPU-only unit tests:
  // updates `entries[first..pages.size())`, uses incremental suffix reach
  // tracking when appending on a matching table/epoch (`first == entries > 0`),
  // and falls back to full 0..pages.size() reach recompute otherwise.
  template <class EntryFn, class PublishFn>
  static void writeTableCore(std::span<const uint32_t> pages, uint32_t first,
                             SplashKvPage *entries, uint64_t tableBytes,
                             uint32_t extentPages, const void *storage, uint64_t epoch,
                             bool isIndex, TableReach *reachedBefore,
                             EntryFn &&entryForPage, PublishFn &&publishReach) {
    if (!entries || tableBytes / sizeof(SplashKvPage) < pages.size()) {
      throw std::logic_error(
          "KV page table is not CPU-visible or too small for its entries");
    }
    if (first > pages.size()) {
      throw std::invalid_argument(
          "KV page table entries start past the end of its pages");
    }
    const bool sameIdentity =
        reachedBefore != nullptr &&
        reachedBefore->storage == storage &&
        reachedBefore->epoch == epoch &&
        reachedBefore->tableContents == entries &&
        reachedBefore->tableBytes == tableBytes &&
        reachedBefore->index == isIndex;
    const bool incremental =
        sameIdentity && reachedBefore->entries > 0 && first == reachedBefore->entries;
    if (incremental) {
      if (first == pages.size()) return;
      std::vector<uint32_t> addedExtents;
      for (size_t index = first; index < pages.size(); ++index) {
        const uint32_t page = pages[index];
        if (page == kAbsentPage) {
          entries[index] = SPLASH_KV_PAGE_ABSENT;
          continue;
        }
        const SplashKvPage value = entryForPage(page);
        entries[index] = value;
        if (value == SPLASH_KV_PAGE_ABSENT) continue;
        const uint32_t extent = page / extentPages;
        if (!reachedBefore->containsExtent(extent)) {
          addedExtents.push_back(extent);
        }
      }
      if (addedExtents.empty()) {
        reachedBefore->entries = pages.size();
        return;
      }
      TableReach next = *reachedBefore;
      next.entries = pages.size();
      bool changed = false;
      for (const uint32_t extent : addedExtents) {
        changed |= next.insertExtent(extent);
      }
      if (changed) publishReach(next);
      *reachedBefore = std::move(next);
      return;
    }

    TableReach next;
    next.entries = pages.size();
    next.storage = storage;
    next.epoch = epoch;
    next.tableContents = entries;
    next.tableBytes = tableBytes;
    next.index = isIndex;
    for (size_t index = 0; index < pages.size(); ++index) {
      const uint32_t page = pages[index];
      if (page == kAbsentPage) {
        if (index >= first) entries[index] = SPLASH_KV_PAGE_ABSENT;
        continue;
      }
      const SplashKvPage value = entryForPage(page);
      if (index >= first) entries[index] = value;
      if (value == SPLASH_KV_PAGE_ABSENT) continue;
      next.insertExtent(page / extentPages);
    }
    if (!sameIdentity || next.ranges != reachedBefore->ranges) {
      publishReach(next);
    }
    if (reachedBefore) *reachedBefore = std::move(next);
  }

  // Shared core for PageStorage::clearPages and CPU-only unit tests.
  template <class AllocatedFn, class ClearFn>
  static void clearPagesChecked(bool commandInFlight, std::span<const uint32_t> pages,
                                AllocatedFn &&allocated, ClearFn &&clearPage) {
    if (commandInFlight) {
      throw std::logic_error(
          "cannot clear KV pages while a command is in flight");
    }
    for (const uint32_t page : pages) {
      if (!allocated(page)) {
        throw std::logic_error(
            "cannot clear a KV page of an extent that is not allocated");
      }
    }
    for (const uint32_t page : pages) clearPage(page);
  }

  // Writes the entries kernels reach `pages`' K/V by, from index `first` on,
  // to a CPU-visible GPU page table, which must hold all of them; entries
  // before `first` are left as they are. An Index page's entry is
  // SPLASH_KV_PAGE_ABSENT. The table then names the
  // extents its entries reach, all of `pages` but Index ones
  // (metal::MetalBackend::setTableReach), which each encoder that uses it
  // makes resident. Throws std::logic_error for a table that is not
  // CPU-visible or too small and for a page whose extent is not allocated (a
  // GPU table holds only pages of allocated extents); std::invalid_argument
  // for `first` past the pages.
  void writeEntries(std::span<const uint32_t> pages, uint32_t first,
                    const metal::MetalBuffer &table) const;
  void writeEntries(std::span<const uint32_t> pages, uint32_t first,
                    const metal::MetalBuffer &table, TableReach &reached) const;
  // The same for an index table (ops::BlockIndex::tables), whose entries
  // reach the pages' block index, every page's whatever its form: the GPU
  // address of its extent's index plane, with the page's index in the low
  // bits (SPLASH_KV_PAGE_INDEX_MASK). std::logic_error also without an index.
  void writeIndexEntries(std::span<const uint32_t> pages, uint32_t first,
                         const metal::MetalBuffer &table) const;
  void writeIndexEntries(std::span<const uint32_t> pages, uint32_t first,
                         const metal::MetalBuffer &table, TableReach &reached) const;
  // The page's memory as the host reaches it, and the only code that names
  // it: the bytes of each tensor in each slot the page's form holds, slot
  // by slot as keys, key scales, values and value scales, where
  // splash_kv_offset places them for the kernels, then each layer's pooled
  // keys (indexOffset): an Index page's its pooled keys alone. BF16 pages
  // have no scale bytes. Throws std::logic_error for a page whose extent is
  // not allocated.
  [[nodiscard]] std::vector<std::span<std::byte>> spans(uint32_t page) const;
  // A block's memory, its Layout::blockPages() pages base page first: each
  // layer's tensors in the order of their regions (Layout::region), each
  // from the page that holds the layer, then the base page's pooled keys,
  // what its tier slot holds (kv::SlotFormat). Without a window, the one
  // page's spans(); for a block without its window unit, its base page
  // alone, the layers no window bounds. std::invalid_argument for another
  // count of pages. A tier's reader calls it beside the engine thread, under
  // the lock the extents' allocations and releases take (records_).
  [[nodiscard]] std::vector<std::span<std::byte>> blockSpans(std::span<const uint32_t> pages) const;
  // The bytes of one layer's tensors on the page of its block that holds it
  // (Layout::blockPage), by SPLASH_KV_KEYS to SPLASH_KV_VALUE_SCALES (empty
  // scales for BF16), and of each layer's pooled keys: the pieces of
  // spans(). layerSpans() throws std::logic_error for an Index page and
  // std::out_of_range for a layer past the layout; indexSpans() is empty
  // without an index.
  [[nodiscard]] std::array<std::span<std::byte>, 4> layerSpans(uint32_t page, uint32_t layer) const;
  [[nodiscard]] std::vector<std::span<std::byte>> indexSpans(uint32_t page) const;

private:
  struct Extent final {
    // Empty while the extent is not allocated.
    metal::MetalBuffer buffer;
    // The buffer's GPU address, zero while it is not allocated.
    uint64_t address = 0;
    PageForm form = PageForm::Full;
  };

  [[nodiscard]] size_t extentIndex(uint32_t page) const;
  // The page's allocated extent; std::logic_error while it is not allocated.
  [[nodiscard]] const Extent &allocatedExtent(uint32_t page) const;
  // Where an extent's index plane starts in its buffer: after the regions
  // its form holds.
  [[nodiscard]] uint64_t indexPlaneOffset(PageForm form) const noexcept {
    return uint64_t{extentPages_} * layout_.regions(form) * layout_.bytesPerLayerPage();
  }
  // The page's spans of its first `regions` slots, then of its index.
  [[nodiscard]] std::vector<std::span<std::byte>> spans(uint32_t page, uint32_t regions) const;
  [[nodiscard]] std::array<std::span<std::byte>, 4> slotSpans(uint32_t page, uint32_t slot) const;
  template <class Entry>
  void writeTable(std::span<const uint32_t> pages, uint32_t first, const metal::MetalBuffer &table,
                  bool isIndex, TableReach *reachedBefore, Entry entry) const;
  void writeEntriesImpl(std::span<const uint32_t> pages, uint32_t first,
                        const metal::MetalBuffer &table, TableReach *reached) const;
  void writeIndexEntriesImpl(std::span<const uint32_t> pages, uint32_t first,
                             const metal::MetalBuffer &table, TableReach *reached) const;

  metal::MetalBackend &backend_;
  metal::AllocationAdmission admitAllocation_;
  Layout layout_;
  uint32_t pageCount_ = 0;
  uint32_t extentPages_ = 0;
  std::vector<SplashKvLayer> layers_;
  // The layer of each region, in region order (Layout::region).
  std::vector<uint32_t> regionLayers_;
  std::vector<Extent> extents_;
  // Bumped whenever releaseExtent or copyPages may invalidate cached
  // TableReach assumptions over existing entries.
  std::atomic<uint64_t> reachEpoch_{0};
  // Held where an extent's record changes (allocateExtent, releaseExtent)
  // and where a tier's reader finds a block's spans (blockSpans): a window
  // part's read holds the unit pages it fills but not its block's base page
  // (engine::Cache::startUnitRead), whose extent a reclaim may release while
  // the reader finds the base's spans, which it then leaves.
  mutable std::mutex records_;
};

} // namespace splash::kv
