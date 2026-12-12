#include "model/Qwen4ExpTarget.hpp"

#include "metal/abi/BlockIndexer.h"
#include "model/Qwen4Exp.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

ops::HyperShape hyperShape(const QwenTargetGeometry &g) { return {g.hiddenSize, g.hyperConnections, g.hyperRank}; }
ops::NgramShape ngramShape(const QwenTargetGeometry &g) {
  return {g.hiddenSize, g.hyperConnections, g.pleConvolutionTaps, g.pleNgram};
}

// The QSA indexer's fp32 query and key projections of `rows` rows, one float
// segment each (Qwen4Exp.cpp readIndexer), each on the float tile of its own
// width: in one dispatch when the two take the same tile.
void addIndexerProjections(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                           const Qwen4IndexerWeights &indexer, metal::MetalBuffer query, metal::MetalBuffer key,
                           uint32_t rows) {
  const auto projection = [&](const ops::Projection &weights, metal::MetalBuffer output) {
    const auto &segments = weights.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("the QSA indexer projections are single float segments");
    return ops::FloatProjection{&segments.front(), std::move(output), weights.outputSize, 0,
                                linear.ggufFloatTile(rows, weights.outputSize, segments.front().formatId)};
  };
  const std::array<ops::FloatProjection, 2> projections{projection(indexer.query, std::move(query)),
                                                        projection(indexer.key, std::move(key))};
  ops::addGgufFloat(graph, std::move(input), projections, rows, ops::FloatOutput::Float32);
}

// The QSA indexer's key projection alone when no row attends sparsely: skips
// the query projection (80% of indexer weight reads) and writes bf16 directly
// into `keys` for float weights, returning true when `keys` is already written.
bool addIndexerKeyProjection(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                             const Qwen4IndexerWeights &indexer, metal::MetalBuffer fp32Key,
                             metal::MetalBuffer bf16Keys, uint32_t rows) {
  const auto &segments = indexer.key.blocks().segments;
  if (segments.size() != 1 || !segments.front().isFloat())
    throw std::invalid_argument("the QSA indexer projections are single float segments");
  const ops::QuantizedSegment &segment = segments.front();
  const ops::FloatTile tile = linear.ggufFloatTile(rows, indexer.key.outputSize, segment.formatId);
  if (!segment.quantizedRows()) {
    ops::addGgufFloat(graph, std::move(input), segment, std::move(bf16Keys), rows, indexer.key.outputSize, 0,
                      ops::FloatOutput::BFloat16, tile);
    return true;
  }
  ops::addGgufFloat(graph, std::move(input), segment, std::move(fp32Key), rows, indexer.key.outputSize, 0,
                    ops::FloatOutput::Float32, tile);
  return false;
}

// A prompt chunk's rows as its layout holds them
// (QwenTargetPrefillBuffers::laneRows): its sequences' `rows` rows, each at
// most the longest's.
ops::LayoutRows promptRows(std::span<const QwenTargetPrefillSequence> sequences, uint32_t rows) {
  uint32_t longest = 0;
  for (const QwenTargetPrefillSequence &sequence : sequences) longest = std::max(longest, sequence.rows);
  return {static_cast<uint32_t>(sequences.size()), rows, longest};
}

// Where each attention layer's QSA index sits in the extents of `kv` that
// index tables reach (kv::PageStorage::writeIndexEntries).
std::vector<uint32_t> indexOffsets(const kv::PageStorage &kv, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers; ++layer) result.push_back(kv.indexOffset(layer));
  return result;
}

// The draft's capture of a layer's output: the mean of its output streams,
// `rows` rows from row `sourceRow` of `streams`, into capture slot `slot` of
// the captured hidden rows from row `destinationRow`.
void addStreamCapture(metal::CommandGraph &graph, const QwenTargetGeometry &geometry, uint32_t slot,
                      metal::MetalBuffer streams, metal::MetalBuffer captured, uint32_t destinationRow,
                      uint32_t rows) {
  const uint32_t width = geometry.hiddenSize, capturedWidth = geometry.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
  ops::HyperConnection::addStreamMean(graph, std::move(streams), std::move(captured),
                                      {destinationRow, capturedWidth, slot * width}, hyperShape(geometry), rows);
}

struct ConcurrentScope final {
  metal::CommandGraph &graph;
  bool active;
  explicit ConcurrentScope(metal::CommandGraph &g, bool on = true) : graph(g), active(on) { if (active) graph.beginConcurrent(); }
  ~ConcurrentScope() { if (active) graph.endConcurrent(); }
};

// Single concurrent-safe wave: no rotation/float/prepare/quantize RAW or multi-segment split-K scratch race.
bool singleWaveProjection(const ops::Projection &p, const ops::LinearPlan &plan,
                          const ops::PreparedInput &prepared, const metal::MetalBuffer &input) {
  const auto &s = p.blocks().segments;
  if (p.rotation || p.planeInputs() || s.empty() || plan.workload().epilogue != ops::LinearEpilogue::None ||
      plan.destination() != ops::FloatOutput::BFloat16 ||
      std::any_of(s.begin(), s.end(), [](const ops::QuantizedSegment &seg) { return seg.isFloat(); }))
    return false;
  if (const auto scratch = plan.scratchSize(); scratch.input)
    return plan.input() == ops::LinearInput::Table16 && prepared.layout == ops::LinearInput::Table16 &&
           prepared.source.sameView(input);
  const auto c = plan.configuration();
  return s.size() <= 1 || c.splits == 1 || c.decodeInt8 || plan.workload().rows <= ops::kMaximumDecodeTileRows ||
         plan.scratchSize().counters > uint64_t{2} * (plan.workload().matrix.outputSize / GGUF_TILE_COLUMNS) * 4;
}

template <class Pending, class Capture>
bool addAttentionPhase1(metal::CommandGraph &graph, const ops::Linear &linear, const QwenTargetPrefillBuffers &b,
                        const Qwen4Scratch &h, uint32_t rows, const Pending &pending,
                        const Qwen4IndexerWeights &indexer, metal::MetalBuffer keys, bool sparse, Capture &&capture) {
  const auto addQkv = [&](const ops::LinearPlan &p) {
    linear.add(graph, {.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch, .prepared = pending.input}, pending.mixer->inputProjection, p);
  };
  std::optional<ops::LinearPlan> plan;
  bool concurrentQkv = false;
  if (pending.mixer && !(concurrentQkv = singleWaveProjection(pending.mixer->inputProjection, plan.emplace(linear.plan(pending.mixer->inputProjection, rows)), pending.input, b.normalized)))
    addQkv(*plan);
  const ConcurrentScope scope(graph, concurrentQkv || pending.draftCaptureId.has_value());
  if (concurrentQkv) addQkv(*plan);
  const bool direct = sparse ? (addIndexerProjections(graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, rows), false)
                             : addIndexerKeyProjection(graph, linear, b.normalized, indexer, h.indexerKey, std::move(keys), rows);
  if (pending.draftCaptureId) capture(*pending.draftCaptureId);
  return direct;
}

void addIndexerPostProject(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                           const QwenTargetPrefillBuffers &b, const Qwen4Scratch &h, const Qwen4IndexerWeights &indexer,
                           const QwenTargetGeometry &g, metal::MetalBuffer queries, metal::MetalBuffer keys,
                           const ops::LayoutRows &layout, bool sparse, bool directKeys) {
  const auto f32 = [&](const metal::MetalBuffer &buf, uint32_t w) { return backend.view(buf, 0, uint64_t{layout.rows} * w * 4); };
  if (sparse)
    ops::BlockIndexer::addProject(graph, f32(h.indexerQuery, g.indexerHeads * g.indexerHeadDimension),
                                  f32(h.indexerKey, g.indexerHeadDimension), indexer.queryNorm, f32(b.ropeCos, g.rotaryPairs),
                                  f32(b.ropeSin, g.rotaryPairs), std::move(queries), std::move(keys), b.laneRows, layout);
  else if (!directKeys)
    ops::BlockIndexer::addProjectKeys(graph, f32(h.indexerKey, g.indexerHeadDimension), std::move(keys), b.laneRows, layout);
}

} // namespace

Qwen4ExpTarget::Qwen4ExpTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                               metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                               uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights),
      steps_(weights, geometry_, backend, prefillChunks),
      lastTileLayouts_(backend_.allocateBuffer(
          uint64_t{prefillChunks} * ExecutionLimits::maximumBatchWidth * sizeof(SplashLaneRows),
          metal::BufferStorage::Shared, "qwen4-last-tile-layouts")) {
  static_assert(Qwen4ExpLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  const LayerLoop loop = weights.layout.loop();
  if (weights.layers.size() != loop.weightLayers || weights.loop.has_value() != weights.layout.looped())
    throw std::invalid_argument("Qwen4 weights do not match their layout's loop");
  for (uint32_t application = 0; application < loop.applications(); ++application)
    applications_.push_back(&weights.layers[loop.weightLayer(application)]);
  requireLayers(applications_.size(),
                static_cast<size_t>(std::ranges::count_if(applications_, [](const Qwen4ExpLayerWeights *layer) {
                  return std::holds_alternative<QwenAttentionWeights>(layer->mixer);
                })));
  requireSharedAttention();
  requireDraftRows(false, false);
}

QwenTargetScratchBytes Qwen4ExpTarget::allocatedScratchBytes() const noexcept {
  QwenTargetScratchBytes bytes = steps_.allocatedBytes();
  bytes.prefill += lastTileLayouts_.allocatedBytes();
  return bytes;
}

std::vector<uint32_t> Qwen4ExpTarget::verifyTableRows(const ops::LaneRows &rows) const {
  return steps_.verifyPleRows(rows);
}

std::vector<metal::MetalBuffer> Qwen4ExpTarget::addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  const std::vector<uint32_t> offsets = indexOffsets(kv, geometry_.kvLayout.attentionLayers);
  // The inputs of the chunks' rows are written once, for their first layer.
  const bool begins = !layers.first;
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    planAttention(step);
    step.indexOffsets = offsets;
    step.singleStep = steps.size() == 1;
    step.rangeFirst = layers.first;
    step.rangeEnd = layers.end;
    step.chunkIndex = index;
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      // A decode step's inputs are its lanes' (prepareVerifyLane,
      // addVerifyInput): the QSA blocks a lane's rows may complete from its
      // position.
      step.scratch = steps_.verifyScratch(decodeStorageRows(geometry_.lanes));
      std::array<uint32_t, ExecutionLimits::maximumBatchWidth> positions{};
      for (uint32_t lane = 0; lane < d->step.lanes; ++lane)
        positions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
      step.laneBlocks = steps_.verifyBlocks(std::span(positions).first(d->step.lanes));
    } else {
      step.scratch = steps_.prefillScratch(index);
      step.blocks = begins ? steps_.preparePrefill(index, chunks[index]) : steps_.prefillBlocks(index, chunks[index]);
    }
    step.ffn = {.input = step.buffers.normalized,
                .residual = step.scratch.zeros,
                .output = step.scratch.branch,
                .scratch = step.buffers.moe};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  if (begins && !chunks.front().decode) steps_.readAhead(chunks);
  return addPrefillLayers(std::span(steps), *this, layers);
}

ops::PreparedInput Qwen4ExpTarget::addMix(PrefillStep &step, const Qwen4HyperWeights &hyper,
                                          metal::MetalBuffer output, bool combines,
                                          const ops::Projection *next, uint32_t rows) const {
  const uint32_t mixRows = rows ? rows : step.rows;
  const Qwen4Scratch &h = step.scratch;
  const ops::LinearScratch scratch = step.buffers.linearScratch;
  const ops::Linear &linear = this->linear(step);
  const ops::HyperShape hs = hyperShape(geometry_);
  {
    const bool copyAnchor = std::exchange(step.copyLoopAnchor, false) && !combines;
    const ConcurrentScope scope(step.graph, copyAnchor);
    if (copyAnchor)
      ops::RowCopy::add(step.graph, h.streams, {0, 2 * geometry_.streamWidth(), 0}, h.loopAnchor,
                        {0, 2 * geometry_.streamWidth(), 0}, mixRows, 2 * geometry_.streamWidth());
    ops::HyperConnection::addNorm(step.graph, h.streams, hyper.norm, hyper.inject, h.normalized, h.weights, hs,
                                  mixRows, combines ? h.branch : metal::MetalBuffer{});
  }
  const ops::LinearPlan downPlan = linear.plan(hyper.down, mixRows), upPlan = linear.plan(hyper.up, mixRows);
  const bool lowInDown =
      upPlan.input() == ops::LinearInput::Plain && ops::Linear::takesHyperLow(downPlan, hyper.down);
  linear.add(step.graph, {.input = h.normalized, .output = h.low, .scratch = scratch}, hyper.down,
             lowInDown ? linear.plan(hyper.down, mixRows, ops::LinearEpilogue::HyperLow) : downPlan);
  ops::PreparedInput prepared =
      lowInDown ? ops::PreparedInput{}
                : ops::HyperConnection::addLow(step.graph, h.low, hs, mixRows, scratch, upPlan.input());
  const ops::LinearInput nextInput = next ? linear.plan(*next, mixRows).input() : ops::LinearInput::Plain;
  if (linear.tryAddHyperMix(step.graph, hyper.up, upPlan, h.low, h.normalized, output, hs, nextInput)) return {};
  if (nextInput == ops::LinearInput::Plain && ops::Linear::takesHyperMix(upPlan, hyper.up)) {
    linear.add(step.graph,
               {.input = h.low, .output = std::move(output), .residual = h.normalized, .scratch = scratch,
                .prepared = std::move(prepared)},
               hyper.up, linear.plan(hyper.up, mixRows, ops::LinearEpilogue::HyperMix));
    return {};
  }
  linear.add(step.graph, {.input = h.low, .output = h.gate, .scratch = scratch, .prepared = std::move(prepared)},
             hyper.up, upPlan);
  return ops::HyperConnection::addMix(step.graph, h.normalized, h.gate, std::move(output), hs, mixRows, scratch,
                                      nextInput);
}

void Qwen4ExpTarget::addPrefillBegin(PrefillStep &step) const {
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams, hyperShape(geometry_),
                                step.rows);
}

bool Qwen4ExpTarget::attends(uint32_t index) const {
  return std::holds_alternative<QwenAttentionWeights>(applications_[index]->mixer);
}

bool Qwen4ExpTarget::defersCombine(const PrefillStep &step, uint32_t index) const {
  if (!step.decode && (!step.singleStep || index < step.rangeFirst ||
                       (index + 1 >= step.rangeEnd && step.rangeEnd != applications_.size())))
    return false;
  const bool next = index + 1 < applications_.size();
  const bool readsStreams = next && (applications_[index + 1]->ple || loops(index + 1));
  return !readsStreams && (geometry_.draftReadsNextMix || !geometry_.captureSlot(index));
}

void Qwen4ExpTarget::planLastLayerRows(PrefillStep &step, uint32_t index) const {
  step.readRows.clear();
  if (step.decode || index + 1 != applications_.size() || !attends(index) || loops(index) ||
      step.rows < GGUF_PREFILL_ROWS || step.sequences.size() >= step.rows)
    return;
  const bool lastLayerCaptured =
      geometry_.captureSlot(index).has_value() &&
      std::ranges::any_of(step.sequences, [](const QwenTargetPrefillSequence &s) { return s.captureCount != 0; });
  const bool allIntermediate =
      !step.sequences.empty() &&
      std::ranges::all_of(step.sequences, [](const QwenTargetPrefillSequence &s) {
        return uint64_t{s.chunk.committed_tokens} + s.rows < s.request.tokens.size();
      });
  if (lastLayerCaptured || !allIntermediate) return;
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    step.readRows.push_back(sequence.rowBegin + sequence.rows - 1);
  if (step.moe)
    step.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, step.outputRows(),
                              ops::StepKind::Prefill);
}

void Qwen4ExpTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const uint32_t rows = step.rows;
  const auto f32Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<float>(buffer, begin, count, width);
  };
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<uint16_t>(buffer, begin, count, width);
  };
  const Qwen4ExpLayerWeights &layer = *applications_[index];
  planLastLayerRows(step, index);
  const bool combinesMixer = index && defersCombine(step, index - 1);
  step.copyLoopAnchor = !layer.ple && !combinesMixer && loops(index) && weights_.layout.loop().pass(index) == 0 &&
                        weights_.layout.loop().weightLayer(index) == weights_.layout.loop().first;
  if (!step.copyLoopAnchor) addLoop(step, index);
  if (layer.ple) {
    const Qwen4PleWeights &ple = *layer.ple;
    const ops::NgramShape ps = ngramShape(geometry_);
    const ops::Linear &linear = this->linear(step);
    addPleGather(step.graph, h, rows * geometry_.pleHeads());
    linear.addProjection(step.graph, h.pleRows, ple.key, h.gate, rows, b.linearScratch);
    linear.addProjection(step.graph, h.pleRows, ple.value, h.pleValue, rows, b.linearScratch);
    ops::NgramEmbedding::addGate(step.graph, h.gate, h.pleValue, h.streams, ple.keyNorm, ple.queryNorm,
                                 ple.convolutionNorm, h.pleGated, h.pleConvolution, ps, rows);
    // Every sequence's rows after its history in one dispatch, by the step's
    // layout: a prompt sequence's in order, writing its history after them
    // (and a state captured inside the command the history after its row),
    // a decode lane's each along its path of the lane's tree, whose commit
    // writes the history after the path it accepts.
    std::vector<metal::MetalBuffer> historyIn, historyOut;
    ops::LayoutRows layoutRows;
    metal::MetalBuffer tree;
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      historyIn.push_back(sequence.auxiliaryIn);
      if (!step.decode) historyOut.push_back(sequence.auxiliaryOut);
    }
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      layoutRows = {d->step.lanes, d->step.rows, d->step.laneCap};
      tree = d->tree;
    } else {
      layoutRows = promptRows(step.sequences, rows);
    }
    ops::NgramEmbedding::addConvolution(step.graph, u16Rows(h.pleConvolution, 0, rows, ps.width()), historyIn,
                                        historyOut, ple.convolution, f32Rows(h.pleGated, 0, rows, ps.width()),
                                        f32Rows(h.streams, 0, rows, ps.width()), ps, b.laneRows, layoutRows, tree);
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        addCaptureHistory(step.graph, h, sequence.rowBegin, sequence.auxiliaryIn, capture);
  }
  std::visit(
      [&](const auto &mixer) {
        const ops::PreparedInput input = addMix(step, layer.mixerHyper, b.normalized, combinesMixer, &mixer.inputProjection);
        const bool capturesDraft = geometry_.draftReadsNextMix && index && geometry_.captureSlot(index - 1).has_value();
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>) {
          bool overlap = false;
          if (capturesDraft) {
            const ops::Linear &lin = linear(step);
            const ops::LinearPlan plan = lin.plan(mixer.inputProjection, rows);
            const ConcurrentScope scope(step.graph, (overlap = singleWaveProjection(mixer.inputProjection, plan, input, b.normalized)));
            if (overlap)
              lin.add(step.graph, {.input = b.normalized, .output = b.gdnPacked, .scratch = b.linearScratch, .prepared = input}, mixer.inputProjection, plan);
            addDraftCapture(step, index - 1, b.normalized);
          }
          addPrefillMixer(step, mixer, input, {h.branch, {}}, overlap);
        } else {
          step.pendingAttention = {&mixer, input, capturesDraft ? std::optional(index - 1) : std::nullopt};
          const auto blocks = step.decode ? addDecodeQsa(step, *layer.indexer) : addPrefillQsa(step, *layer.indexer);
          step.pendingAttention = {};
          addPrefillMixer(step, mixer, {}, {h.branch, step.readRows.empty() ? metal::MetalBuffer{} : h.zeros}, blocks, true);
        }
      },
      layer.mixer);
  if (!step.readRows.empty()) {
    const uint32_t streamWords = 2 * geometry_.streamWidth();
    const uint32_t weightWords = 2 * geometry_.hyperConnections;
    for (uint32_t row = 0; row < step.readRows.size(); ++row) {
      if (step.readRows[row] == row) continue;
      ops::RowCopy::add(step.graph, h.streams, {step.readRows[row], streamWords, 0}, h.streams, {row, streamWords, 0},
                        1, streamWords);
      ops::RowCopy::add(step.graph, h.weights, {step.readRows[row], weightWords, 0}, h.weights, {row, weightWords, 0},
                        1, weightWords);
    }
  }
  addMix(step, layer.ffnHyper, b.normalized, true, nullptr, step.outputRows());
  ops::MoE::addRouting(step.graph, step.ffn, layer.ffn, *step.moe);
}

bool Qwen4ExpTarget::loops(uint32_t index) const {
  if (!weights_.loop) return false;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index);
  const auto &mixers = weights_.loop->mixers;
  return loop.isLoopLayer(layer) &&
         (layer == loop.first ||
          (loop.pass(index) && std::ranges::find(mixers, layer, &Qwen4LoopMixer::layer) != mixers.end()));
}

void Qwen4ExpTarget::addLoop(PrefillStep &step, uint32_t index) const {
  if (!loops(index)) return;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index), pass = loop.pass(index), rows = step.rows;
  const Qwen4Scratch &h = step.scratch;
  const Qwen4LoopWeights &adapter = *weights_.loop;
  const ops::HyperShape hs = hyperShape(geometry_);
  const uint32_t width = geometry_.streamWidth();
  // The fp32 streams copied bit for bit, two bf16 words a value.
  if (pass == 0) {
    if (layer == loop.first)
      ops::RowCopy::add(step.graph, h.streams, {0, 2 * width, 0}, h.loopAnchor, {0, 2 * width, 0}, rows, 2 * width);
    return;
  }
  const Qwen4LoopPass &gates = adapter.passes[pass - 1];
  if (layer == loop.first) {
    // The entry's projection input: the exit's norm, then the anchor's.
    ops::HyperConnection::addNorm(step.graph, h.streams, adapter.exitNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, 0}, rows, width);
    ops::HyperConnection::addNorm(step.graph, h.loopAnchor, adapter.anchorNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, width}, rows, width);
    addLoopProjection(step, h.loopInput, adapter.entryDown, adapter.entryUp);
    ops::HyperConnection::addLoopEntry(step.graph,
                                       {h.streams, h.loopExit, h.loopAnchor, h.loopDelta, adapter.exitNorm,
                                        gates.entry.first, gates.entry.second},
                                       hs, rows);
  }
  const auto mixer = std::ranges::find(adapter.mixers, layer, &Qwen4LoopMixer::layer);
  if (mixer == adapter.mixers.end()) return;
  const Qwen4LoopGates &mixerGates = gates.mixers[static_cast<size_t>(mixer - adapter.mixers.begin())];
  ops::HyperConnection::addNorm(step.graph, h.loopExit, mixer->norm, {}, h.normalized, {}, hs, rows);
  addLoopProjection(step, h.normalized, mixer->down, mixer->up);
  ops::HyperConnection::addLoopMixer(step.graph, h.streams, h.loopDelta, mixerGates.first, mixerGates.second, hs,
                                     rows);
}

void Qwen4ExpTarget::addLoopProjection(PrefillStep &step, metal::MetalBuffer input, const ops::Projection &down,
                                       const ops::Projection &up) const {
  const ops::Linear &linear = this->linear(step);
  const auto segment = [](const ops::Projection &projection) -> const ops::QuantizedSegment & {
    return projection.blocks().segments.front();
  };
  ops::addGgufFloat(step.graph, std::move(input), segment(down), step.scratch.low, step.rows, down.outputSize, 0,
                    ops::FloatOutput::BFloat16, linear.ggufFloatTile(step.rows, down.outputSize, segment(down).formatId));
  ops::addGgufFloat(step.graph, step.scratch.low, segment(up), step.scratch.loopDelta, step.rows, up.outputSize, 0,
                    ops::FloatOutput::Float32, linear.ggufFloatTile(step.rows, up.outputSize, segment(up).formatId));
}

const ops::BlockMoeWeights *Qwen4ExpTarget::moe(uint32_t index) const { return &applications_[index]->ffn; }

void Qwen4ExpTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const Qwen4Scratch &h = step.scratch;
  ops::MoE::addRouted(step.graph, step.ffn, applications_[index]->ffn, *step.moe);
  if (!defersCombine(step, index))
    ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hyperShape(geometry_),
                                     step.outputRows());
  // The draft reads a decode step's every row of the layers it captures: the
  // mean of their streams, unless it reads the next layer's mix
  // (addPrefillLayer).
  if (geometry_.draftReadsNextMix) return;
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(index))
      addStreamCapture(step.graph, geometry_, *slot, h.streams, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
    addStreamCapture(step.graph, geometry_, slot, rowsOf<float>(h.streams, source, rows, geometry_.streamWidth()),
                     step.buffers.captured, destination, rows);
  });
}

bool Qwen4ExpTarget::supportsDecodeGreedyHead(uint32_t rows, ops::LinearScratch scratch) const noexcept {
  const ops::Linear &decode = operators_.decodeLinear();
  return supportsGreedyFinal(decode, rows) && decode.greedyArgmaxHeadFits(vocabularyProjection(), rows, scratch);
}

// A decode step's head reads every row of the final mix, which takes the
// table the head's plan reads where it runs in one pass (addHead).
metal::MetalBuffer Qwen4ExpTarget::addPrefillEnd(PrefillStep &step) const {
  const bool combines = defersCombine(step, geometry_.layers - 1);
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const ops::Linear &decode = linear(step);
    if (d->greedyArgmax && d->argmaxValues && d->argmaxIndices && d->argmaxScratch &&
        decode.supportsGreedyArgmaxHead(vocabularyProjection(), step.rows) &&
        decode.greedyArgmaxHeadFits(vocabularyProjection(), step.rows, step.buffers.linearScratch)) {
      addMix(step, weights_.finalHyper, d->finalHidden, combines, nullptr);
      addGreedyFinal(step.graph, decode, d->finalHidden, d->argmaxValues, d->argmaxIndices, d->argmaxScratch,
                     step.rows, step.buffers.linearScratch, d->outputTokens);
      return d->finalHidden;
    }
    const ops::Projection *head = step.rows <= ops::kMaximumDecodeTileRows ? &vocabularyProjection() : nullptr;
    addHead(step.graph, decode, d->finalHidden, d->logits, step.rows, step.buffers.linearScratch,
            addMix(step, weights_.finalHyper, d->finalHidden, combines, head));
    return d->finalHidden;
  }
  if (step.readRows.empty()) {
    addMix(step, weights_.finalHyper, step.buffers.hidden[1], combines);
  } else {
    addMix(step, weights_.finalHyper, step.buffers.hidden[0], combines, nullptr, step.outputRows());
    addReadRows(step, step.buffers.hidden[0], step.buffers.hidden[1]);
  }
  return step.buffers.hidden[1];
}

// The indexer projects every sequence's rows in one dispatch, by the chunk's
// layout; then each sequence's QSA is a dispatch of one: it pools the blocks
// its rows complete and keeps the keys of the block they leave open, and
// those of any state captured inside them; a sequence whose rows attend
// sparsely then selects their blocks, its lists after those of the sequences
// before it.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addPrefillQsa(PrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                           uint32_t width) {
    return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
  };
  // A sequence's rows are the whole of the views of them each dispatch takes.
  const auto qsaRows = [&](const QwenTargetPrefillSequence &sequence) {
    return ops::IndexerSequence{sequence.rows,
                                static_cast<uint32_t>(sequence.chunk.committed_tokens),
                                sequence.indexTable,
                                step.indexOffsets[layer],
                                topBlocks,
                                h.maskWords,
                                h.scoreStride};
  };
  bool sparse = false;
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    sparse =
        sparse || ops::BlockIndexer::sparse(static_cast<uint32_t>(sequence.chunk.committed_tokens), sequence.rows, topBlocks);
  const metal::MetalBuffer allKeys = rowsOf<uint16_t>(h.qsaKeys, 0, step.rows, keyWidth);
  const bool directKeys = addAttentionPhase1(step.graph, linear, b, h, step.rows, step.pendingAttention, indexer,
                                             allKeys, sparse, [&](uint32_t id) { addDraftCapture(step, id, b.normalized); });
  const bool hasMixer = step.pendingAttention.mixer != nullptr;
  const bool disjointAux = [&] {
    std::vector<metal::MetalBuffer> writes;
    writes.reserve(step.sequences.size() * 2);
    for (const QwenTargetPrefillSequence &s : step.sequences) {
      writes.push_back(s.auxiliaryOut);
      for (const QwenTargetStateCapture &c : s.stateCaptures) writes.push_back(c.auxiliary);
    }
    for (size_t i = 0; i < writes.size(); ++i) {
      for (const QwenTargetPrefillSequence &s : step.sequences)
        if (writes[i].overlaps(s.auxiliaryIn)) return false;
      for (size_t j = i + 1; j < writes.size(); ++j)
        if (writes[i].overlaps(writes[j])) return false;
    }
    return true;
  }();
  const bool poolWithProjection = hasMixer && !sparse && directKeys && disjointAux;
  if (!poolWithProjection) {
    const ConcurrentScope scope(step.graph, hasMixer && (sparse || !directKeys));
    if (hasMixer) addAttentionProjection(step, *step.pendingAttention.mixer, layer);
    addIndexerPostProject(step.graph, backend_, b, h, indexer, geometry_, rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth), allKeys, promptRows(step.sequences, step.rows), sparse, directKeys);
  }
  std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
  std::vector<ops::BlockListRows> sparseRows;
  uint32_t lists = 0;
  const bool lastTilesOnly = !step.readRows.empty();
  SplashLaneRows *const lastTileRows =
      lastTilesOnly && sparse
          ? static_cast<SplashLaneRows *>(lastTileLayouts_.contents()) +
                uint64_t{step.chunkIndex} * ExecutionLimits::maximumBatchWidth
          : nullptr;
  if (lastTileRows)
    std::memset(lastTileRows, 0, ExecutionLimits::maximumBatchWidth * sizeof(SplashLaneRows));
  {
    const ConcurrentScope scope(step.graph, disjointAux);
    if (poolWithProjection) addAttentionProjection(step, *step.pendingAttention.mixer, layer);
    for (size_t index = 0; index < step.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = step.sequences[index];
      const metal::MetalBuffer keys = u16Rows(h.qsaKeys, sequence, keyWidth),
                               pending = steps_.qsaPending(sequence.auxiliaryIn, layer);
      const ops::IndexerSequence rows = qsaRows(sequence);
      ops::BlockIndexer::addPool(step.graph, {step.blocks[index].records, step.blocks[index].count, keys, pending},
                                 indexer.keyNorm, b.ropeInverseFrequencies, geometry_.ropeScaling.attentionFactor(), rows);
      ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(sequence.auxiliaryOut, layer),
                                    rows.firstPosition, sequence.rows);
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(capture.auxiliary, layer),
                                      rows.firstPosition, capture.row);
    }
  }
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const ops::IndexerSequence rows = qsaRows(sequence);
    if (!ops::BlockIndexer::sparse(rows.firstPosition, sequence.rows, topBlocks)) continue;
    const auto &attentionSequence = step.attention->sequences()[index];
    const uint32_t tiles = attentionSequence.tiles();
    if (lastTilesOnly) {
      const uint32_t tileRowBegin = attentionSequence.lastTileRowBegin();
      const uint32_t tileRowCount = sequence.rows - tileRowBegin;
      const uint32_t tileFirstPosition = rows.firstPosition + tileRowBegin;
      const ops::IndexerSequence tileRows{tileRowCount, tileFirstPosition, sequence.indexTable,
                                          step.indexOffsets[layer], topBlocks, h.maskWords, h.scoreStride};
      ops::BlockIndexer::addSelect(
          step.graph, rowsOf<uint16_t>(h.qsaQueries, sequence.rowBegin + tileRowBegin, tileRowCount, queryWidth),
          h.qsaScores, h.scoreRows,
          rowsOf<uint32_t>(h.qsaMask, sequence.rowBegin + tileRowBegin, tileRowCount, h.maskWords), tileRows);
      blocks[index] = {h.qsaLists, h.qsaListCounts, h.listStride, lists};
      sparseRows.push_back({static_cast<uint32_t>(index), tileRowCount, tileFirstPosition, lists + tiles - 1});
      lastTileRows[index] = {sequence.rowBegin + tileRowBegin, tileRowCount};
    } else {
      ops::BlockIndexer::addSelect(step.graph, u16Rows(h.qsaQueries, sequence, queryWidth), h.qsaScores, h.scoreRows,
                                   rowsOf<uint32_t>(h.qsaMask, sequence.rowBegin, sequence.rows, h.maskWords), rows);
      blocks[index] = {h.qsaLists, h.qsaListCounts, h.listStride, lists};
      sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, rows.firstPosition, lists});
    }
    lists += tiles;
  }
  if (!sparseRows.empty()) {
    const metal::MetalBuffer layout =
        lastTilesOnly
            ? backend_.view(lastTileLayouts_,
                            uint64_t{step.chunkIndex} * ExecutionLimits::maximumBatchWidth * sizeof(SplashLaneRows),
                            ExecutionLimits::maximumBatchWidth * sizeof(SplashLaneRows))
            : b.laneRows;
    ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, sparseRows, {layout, step.rows},
                                       {h.qsaLists, h.qsaListCounts, h.listStride, 0});
  }
  return blocks;
}

void Qwen4ExpTarget::addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                                       metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const {
  const ops::NgramShape ps = ngramShape(geometry_);
  ops::NgramEmbedding::addHistory(graph, rowsOf<uint16_t>(scratch.pleConvolution, rowBegin, capture.row, ps.width()),
                                  std::move(auxiliaryIn), capture.auxiliary, ps, capture.row);
}

void Qwen4ExpTarget::addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                      metal::MetalBuffer captured) const {
  addCaptureHistory(graph, steps_.prefillScratch(0), 0, std::move(auxiliaryIn), {.row = 1, .auxiliary = captured});
}

void Qwen4ExpTarget::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                       std::span<const uint32_t> path) {
  steps_.prepareVerifyLane(lane, position, request, path);
}

void Qwen4ExpTarget::startVerifyReads() { steps_.startVerifyReads(); }

void Qwen4ExpTarget::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  steps_.addVerifyInput(graph, input);
}

// Every lane's QSA in one dispatch of each kernel, over its rows as the
// step lays them out on the device: a row that completes a block keeps the
// block, pooled from its path, as its block key, and a lane's rows select
// from the blocks complete before its anchor and their paths' block keys.
// Once a lane's rows attend sparsely, every lane's attends through its
// list: a lane's rows that keep every block select them all.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addDecodeQsa(PrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers &d = *step.decode;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const uint32_t lanes = d.step.lanes, laneCap = d.step.laneCap;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> indexTables;
  bool sparse = false;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    firstPositions[lane] = step.chunks[lane].committed_tokens;
    indexTables[lane] = step.sequences[lane].indexTable;
    sparse = sparse || ops::BlockIndexer::sparse(firstPositions[lane], laneCap, topBlocks);
  }
  const ops::IndexerTreeRows tree{b.laneRows,
                                  d.tree,
                                  step.rows,
                                  laneCap,
                                  std::span(firstPositions).first(lanes),
                                  {std::span(indexTables).first(lanes), step.indexOffsets[layer]},
                                  topBlocks,
                                  h.maskWords,
                                  h.scoreStride};
  const metal::MetalBuffer queries = rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth);
  // The layer's keys and block keys, which the commit reads after the last
  // layer, and each lane's pending keys before the step.
  const metal::MetalBuffer keys = rowsOf<uint16_t>(h.qsaKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(h.qsaBlockKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> pending;
  for (uint32_t lane = 0; lane < lanes; ++lane) pending[lane] = steps_.qsaPending(step.sequences[lane].auxiliaryIn, layer);
  const bool directKeys = addAttentionPhase1(step.graph, linear, b, h, step.rows, step.pendingAttention, indexer, keys,
                                             sparse, [&](uint32_t id) { addDraftCapture(step, id, b.normalized); });
  const bool hasMixer = step.pendingAttention.mixer != nullptr, poolInPhase2 = !sparse && directKeys;
  const auto addTreePool = [&] {
    ops::BlockIndexer::addTreePool(
        step.graph, {step.laneBlocks.records, std::span(step.laneBlocks.counts).first(lanes),
                     step.laneBlocks.laneRecords, keys, std::span(pending).first(lanes)},
        blockKeys, indexer.keyNorm, b.ropeInverseFrequencies, geometry_.ropeScaling.attentionFactor(), tree);
  };
  {
    const ConcurrentScope scope(step.graph, hasMixer);
    if (hasMixer) addAttentionProjection(step, *step.pendingAttention.mixer, layer);
    if (poolInPhase2) addTreePool();
    else addIndexerPostProject(step.graph, backend_, b, h, indexer, geometry_, queries, keys, {lanes, step.rows, laneCap}, sparse, directKeys);
  }
  if (!poolInPhase2) addTreePool();
  if (!sparse) return std::vector<ops::AttentionBlocks>(lanes, {h.qsaLists, h.qsaListCounts, 0, 0});
  const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(h.qsaRowMasks, 0, step.rows, 1);
  const ops::AttentionBlocks lists{h.qsaLists, h.qsaListCounts, h.listStride, 0, {}, {}, rowMasks};
  ops::BlockIndexer::addTreeSelect(step.graph, queries, blockKeys, h.qsaScores,
                                   rowsOf<uint32_t>(h.qsaMask, 0, step.rows, h.maskWords), rowMasks, tree,
                                   h.qsaSelectScratch);
  // A lane's tiles at the lane cap take their lists after the lanes before
  // it, as a prompt chunk's sequences' do, a tile past its rows an empty one.
  std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
  std::vector<ops::AttentionBlocks> blocks(lanes, lists);
  for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
    laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
    blocks[lane].list = list;
    list += step.attention->sequences()[lane].tiles();
  }
  ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, std::span(laneLists).first(lanes),
                                     {b.laneRows, step.rows}, lists);
  return blocks;
}

void Qwen4ExpTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                  metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
}

void Qwen4ExpTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                    const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const uint32_t lanes = step.lanes;
  const ops::NgramShape shape = ngramShape(geometry_);
  const ops::LayoutRows rows{lanes, step.rows, step.laneCap};
  const Qwen4Scratch scratch = steps_.verifyScratch(rows.rows);
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> in, out;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    in[lane] = steps_.qsaPending(buffers.auxiliaryIn[lane], 0, layers);
    out[lane] = steps_.qsaPending(buffers.auxiliaryOut[lane], 0, layers);
  }
  const auto positions = steps_.verifyPositions(lanes);
  const ConcurrentScope scope(graph);
  ops::NgramEmbedding::addCommit(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, rows.rows, shape.width()),
                                 std::span(buffers.auxiliaryIn).first(lanes),
                                 std::span(buffers.auxiliaryOut).first(lanes), buffers.retainedRows, shape,
                                 buffers.laneRows, rows);
  ops::BlockIndexer::addCommit(graph, {scratch.qsaKeys, scratch.qsaBlockKeys, layers, scratch.keyLayerRows,
                                       buffers.retainedRows, buffers.laneRows, std::span(positions).first(lanes),
                                       std::span(in).first(lanes), std::span(out).first(lanes),
                                       std::span(buffers.indexTables).first(lanes), buffers.indexLayerBytes});
}

void Qwen4ExpTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                  const ops::StepRows &step) const {
  const ops::NgramShape shape = ngramShape(geometry_);
  const Qwen4Scratch scratch = steps_.verifyScratch(step.rows);
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  const std::array<uint32_t, 1> anchor{buffers.position};
  const std::array<metal::MetalBuffer, 1> in{steps_.qsaPending(buffers.auxiliaryIn, 0, layers)},
      out{steps_.qsaPending(buffers.foldAuxiliary, 0, layers)};
  const ConcurrentScope scope(graph);
  QwenTarget::addStateFold(graph, buffers, rows, step);
  ops::NgramEmbedding::addFold(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, step.rows, shape.width()),
                               buffers.auxiliaryIn, buffers.foldAuxiliary, buffers.retainedRows, shape,
                               buffers.laneRows, step.rows, rows);
  ops::BlockIndexer::addFold(graph,
                             {.keys = scratch.qsaKeys,
                              .blockKeys = scratch.qsaBlockKeys,
                              .layers = layers,
                              .layerRows = scratch.keyLayerRows,
                              .paths = buffers.retainedRows,
                              .laneRows = buffers.laneRows,
                              .anchors = anchor,
                              .pendingIn = in,
                              .pendingOut = out},
                             rows);
}

void Qwen4ExpTarget::addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const {
  if (!weights_.streamedTable) {
    ops::Embedding::add(graph, scratch.pleIndices, weights_.pleTable, scratch.pleRows, count);
    return;
  }
  // A decode step's stage, whose beside dispatches end here
  // (Qwen4Steps::addVerifyInput).
  graph.joinHost();
  // At most `count` distinct rows, each slot below it: the gather of the
  // table's rows with the staging as a table of `count` rows, so a row's
  // values are computed exactly as from the table.
  const ops::EmbeddingWeights staged{count, geometry_.pleHeadDimension,
                                     ops::StoredRows(scratch.pleStaging, weights_.pleFormat)};
  ops::Embedding::add(graph, scratch.pleSlots, staged, scratch.pleRows, count);
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights) {
  const auto hyper = [&](const Qwen4HyperWeights &mix) {
    geometry.include(mix.down);
    geometry.include(mix.up);
  };
  for (const Qwen4ExpLayerWeights &layer : weights.layers) {
    hyper(layer.mixerHyper);
    hyper(layer.ffnHyper);
    if (layer.indexer) {
      geometry.include(layer.indexer->query);
      geometry.include(layer.indexer->key);
    }
    if (layer.ple) {
      geometry.include(layer.ple->key);
      geometry.include(layer.ple->value);
    }
  }
  hyper(weights.finalHyper);
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<Qwen4ExpTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes) {
  QwenTargetScratchBytes bytes = Qwen4Steps::scratchBytes(geometry, tableRowBytes, prefillChunks, layout.looped());
  bytes.prefill += uint64_t{prefillChunks} * ExecutionLimits::maximumBatchWidth * sizeof(SplashLaneRows);
  return bytes;
}

// A stage takes a prefill chunk's table rows, pleHeads() for each of its
// rows (Qwen4Steps::preparePrefill), and the read-ahead of the next prefill
// command, a group's chunks at most (Qwen4Steps::readAhead), may have them
// queued or in flight beside a chunk's more.
SparseRowStoreOptions streamedTableRows(const Qwen4ExpLayout &layout) {
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * layout.pleHeads();
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

} // namespace splash::model
