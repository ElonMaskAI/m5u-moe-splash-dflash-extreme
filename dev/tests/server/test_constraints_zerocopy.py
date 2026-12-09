import array
import ctypes
import importlib
import sys
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from server import protocol as wire
from server.errors import ConstraintError
from server.runtime import MultiplexedRuntime

NO_PARENT = wire.NO_PARENT


class _RowProxy:
    """One row of _TrackedBitmask; counts .any() scans to verify unreached rows
    are skipped."""

    def __init__(self, parent, row_index):
        self._parent = parent
        self._row_index = row_index

    def any(self):
        self._parent.any_calls.append(self._row_index)
        return any(self._parent._raw[self._row_index])


class _TrackedBitmask:
    """2D C-contiguous int32 bitmask exposing the buffer protocol, slice
    indexing, row assignment, and per-row .any() instrumentation."""

    def __init__(self, rows, words_per_mask):
        self.rows = rows
        self.words_per_mask = words_per_mask
        self._raw = ((ctypes.c_int32 * words_per_mask) * rows)()
        self.any_calls: list[int] = []

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.rows)
            assert step == 1 and start == 0
            # Return a C-contiguous 2D ctypes array view sharing the same
            # underlying memory (just like numpy's self.bitmask[:rows]).
            sub_type = (ctypes.c_int32 * self.words_per_mask) * stop
            return sub_type.from_buffer(self._raw)
        return _RowProxy(self, key)

    def __setitem__(self, row_index, value):
        if isinstance(value, _RowProxy):
            src = value._parent._raw[value._row_index]
            dst = self._raw[row_index]
            for i in range(self.words_per_mask):
                dst[i] = src[i]
        else:
            dst = self._raw[row_index]
            for i, word in enumerate(value):
                dst[i] = word

    def tobytes(self, rows=None):
        count = self.rows if rows is None else rows
        return bytes(self[:count])


class _FakeMatcher:
    """Deterministic tree-grammar matcher for testing TokenConstraint.masks()
    without requiring native llguidance."""

    def __init__(self, transitions, masks_by_state, forced_by_state=None, state=0):
        self._transitions = transitions
        self._masks_by_state = masks_by_state
        self._forced_by_state = forced_by_state or {}
        self.state = state

    def deep_copy(self):
        return _FakeMatcher(
            self._transitions, self._masks_by_state, self._forced_by_state, self.state
        )

    def try_consume_tokens(self, tokens):
        state = self.state
        for token in tokens:
            nxt = self._transitions.get((state, token))
            if nxt is None:
                return False
            state = nxt
        self.state = state
        return True

    def compute_ff_tokens(self):
        return list(self._forced_by_state.get(self.state, ()))

    def consume_tokens(self, tokens):
        return self.try_consume_tokens(tokens)

    def consume_token(self, token):
        return self.try_consume_tokens([token])

    def is_error(self):
        return False

    def is_stopped(self):
        return False

    def is_accepting(self):
        return False


def _load_constraints_with_fake_llguidance():
    """Import server.constraints using a lightweight stub when llguidance is
    not installed, returning (constraints_module, cleanup_fn)."""
    try:
        import server.constraints as mod

        return mod, lambda: None
    except ModuleNotFoundError:
        pass

    saved = {
        name: sys.modules.get(name)
        for name in (
            "llguidance",
            "llguidance.numpy",
            "tokenizers",
            "server.tokenization",
            "server.constraints",
        )
    }

    llg = types.ModuleType("llguidance")
    llg.LLMatcher = object
    llg.LLTokenizer = object

    llg_np = types.ModuleType("llguidance.numpy")

    def allocate_token_bitmask(rows, vocabulary):
        words = (vocabulary + 31) // 32
        return _TrackedBitmask(rows, words)

    def fill_next_token_bitmask(matcher, bitmask, row):
        words = matcher._masks_by_state[matcher.state]
        dst = bitmask._raw[row]
        for i in range(bitmask.words_per_mask):
            dst[i] = words[i] if i < len(words) else 0

    llg_np.allocate_token_bitmask = allocate_token_bitmask
    llg_np.fill_next_token_bitmask = fill_next_token_bitmask

    tok_mod = types.ModuleType("tokenizers")
    tok_mod.Tokenizer = object

    sys.modules["llguidance"] = llg
    sys.modules["llguidance.numpy"] = llg_np
    sys.modules.setdefault("tokenizers", tok_mod)
    sys.modules.pop("server.constraints", None)
    mod = importlib.import_module("server.constraints")

    def cleanup():
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    return mod, cleanup


class MaskProtocolZeroCopyTest(unittest.TestCase):
    """Protocol serialization of MaskResponseFrame with memoryview and bytes."""

    def test_serialize_message_memoryview_matches_bytes_bit_for_bit(self):
        raw_words = array.array("I", [0x01020304, 0xCAFEBABE, 0x000000FF, 0x80000001])
        raw_bytes = raw_words.tobytes()
        forced = (1, 42, 2, 7)

        expected = wire.serialize_message(
            wire.MaskResponseFrame(11, 22, raw_bytes, forced)
        )

        # bytearray
        ba = bytearray(raw_bytes)
        self.assertEqual(
            wire.serialize_message(wire.MaskResponseFrame(11, 22, ba, forced)),
            expected,
        )

        # memoryview over bytes
        with memoryview(raw_bytes) as mv_bytes:
            self.assertEqual(
                wire.serialize_message(
                    wire.MaskResponseFrame(11, 22, mv_bytes, forced)
                ),
                expected,
            )

        # memoryview over 2D C-contiguous int32 buffer cast to 'B'
        buf2d = ((ctypes.c_int32 * 2) * 2)()
        buf2d[0][0] = ctypes.c_int32(0x01020304).value
        buf2d[0][1] = ctypes.c_int32(0xCAFEBABE).value
        buf2d[1][0] = ctypes.c_int32(0x000000FF).value
        buf2d[1][1] = ctypes.c_int32(0x80000001).value
        mv_2d = memoryview(buf2d).cast("B")
        encoded = wire.serialize_message(wire.MaskResponseFrame(11, 22, mv_2d, forced))
        self.assertEqual(encoded, expected)

        # Releasing the memoryview and mutating the backing buffer must not
        # affect the serialized frame.
        mv_2d.release()
        buf2d[0][0] = 0
        buf2d[1][1] = 0
        self.assertEqual(encoded, expected)

        # Signed-byte 1D contiguous memoryview (format='b', itemsize=1)
        with memoryview(ba).cast("b") as mv_signed:
            self.assertEqual(
                wire.serialize_message(
                    wire.MaskResponseFrame(11, 22, mv_signed, forced)
                ),
                expected,
            )

    def test_mask_payload_validation_rejects_invalid_memoryviews(self):
        ba = bytearray(16)

        # Non-contiguous slice
        with memoryview(ba)[::2] as non_contig:
            with self.assertRaises(wire.ProtocolError):
                wire.serialize_message(wire.MaskResponseFrame(1, 2, non_contig, ()))

        # itemsize != 1 (uint32 view without .cast("B"))
        with memoryview(array.array("I", [1, 2, 3, 4])) as u32_view:
            with self.assertRaises(wire.ProtocolError):
                wire.serialize_message(wire.MaskResponseFrame(1, 2, u32_view, ()))

        # 2D byte view (ndim != 1)
        with memoryview(ba).cast("B", (4, 4)) as view_2d:
            with self.assertRaises(wire.ProtocolError):
                wire.serialize_message(wire.MaskResponseFrame(1, 2, view_2d, ()))

        # Non-multiple-of-4 byte length
        with memoryview(bytearray(6)) as bad_len:
            with self.assertRaises(wire.ProtocolError):
                wire.serialize_message(wire.MaskResponseFrame(1, 2, bad_len, ()))

        # Released memoryview
        released = memoryview(ba)
        released.release()
        with self.assertRaises(wire.ProtocolError):
            wire.serialize_message(wire.MaskResponseFrame(1, 2, released, ()))


class TokenConstraintZeroCopyTest(unittest.TestCase):
    """TokenConstraint.masks() returns zero-copy memoryview and skips unreached
    row scans."""

    def test_branching_unreached_rows_skip_any_scan_and_match_tobytes(self):
        constraints_mod, cleanup = _load_constraints_with_fake_llguidance()
        self.addCleanup(cleanup)

        # Build a branching tree with reached and unreached rows:
        #   row 0 (state 0): allows token 1 (mask 0x02)
        #   row 1 (token 1, parent NO_PARENT -> row 0): reached -> state 1 (mask 0x0C, tokens 2,3)
        #   row 2 (token 9, parent 0 -> row 1): rejected -> unreached, copies row 1
        #   row 3 (token 2, parent 1 -> row 2): child of rejected -> unreached, copies row 2
        #   row 4 (token 2, parent 0 -> row 1): reached -> state 2 (mask 0x10, token 4)
        #   row 5 (token 63=EOS, parent 3 -> row 4): stop token -> unreached, copies row 4
        transitions = {(0, 1): 1, (1, 2): 2}
        masks_by_state = {
            0: [0x00000002, 0],
            1: [0x0000000C, 0],
            2: [0x00000010, 0],
        }
        forced_by_state = {1: (2,), 2: (4,)}
        matcher = _FakeMatcher(transitions, masks_by_state, forced_by_state)
        ready = wire.ReadyEvent(1, 1024, False, 64, 8, (63,))

        constraint = constraints_mod.TokenConstraint(matcher, ready)
        tracked = _TrackedBitmask(ready.mask_rows, 2)
        constraint.bitmask = tracked

        # Patch fill_next_token_bitmask on constraints_mod so this test works
        # identically whether real llguidance is installed or stubbed.
        orig_fill = constraints_mod.fill_next_token_bitmask

        def fake_fill(m, bitmask, row):
            words = m._masks_by_state[m.state]
            dst = bitmask._raw[row]
            for i in range(bitmask.words_per_mask):
                dst[i] = words[i] if i < len(words) else 0

        constraints_mod.fill_next_token_bitmask = fake_fill
        try:
            tokens = (1, 9, 2, 2, 63)
            parents = (NO_PARENT, 0, 1, 0, 3)
            masks_mv, forced = constraint.masks(tokens, parents)
        finally:
            constraints_mod.fill_next_token_bitmask = orig_fill

        self.assertIsInstance(masks_mv, memoryview)
        self.assertTrue(masks_mv.c_contiguous)
        self.assertEqual(masks_mv.itemsize, 1)
        self.assertEqual(masks_mv.ndim, 1)

        # Matches bitmask[:6].tobytes() byte-for-byte
        expected_bytes = tracked.tobytes(rows=6)
        self.assertEqual(bytes(masks_mv), expected_bytes)

        # Only reached rows (0, 1, 4) had .any() scanned; unreached rows
        # (2, 3, 5) were skipped!
        self.assertEqual(tracked.any_calls, [0, 1, 4])

        # Verify copied row contents match their parents
        words = array.array("I")
        words.frombytes(masks_mv)
        self.assertEqual(
            list(words),
            [
                0x02, 0,  # row 0 (reached)
                0x0C, 0,  # row 1 (reached)
                0x0C, 0,  # row 2 (unreached -> copied from row 1)
                0x0C, 0,  # row 3 (unreached -> copied from row 2)
                0x10, 0,  # row 4 (reached)
                0x10, 0,  # row 5 (unreached -> copied from row 4)
            ],
        )
        self.assertEqual(forced, (1, 2, 4, 4))

        # Serialize, release, then overwrite bitmask: serialized frame must be
        # unchanged and identical to bytes serialization.
        frame_from_mv = wire.serialize_message(
            wire.MaskResponseFrame(7, 9, masks_mv, forced)
        )
        frame_from_bytes = wire.serialize_message(
            wire.MaskResponseFrame(7, 9, expected_bytes, forced)
        )
        self.assertEqual(frame_from_mv, frame_from_bytes)

        masks_mv.release()
        for r in range(6):
            tracked._raw[r][0] = 0
        self.assertEqual(frame_from_mv, frame_from_bytes)

    def test_empty_reached_row_raises_constraint_error(self):
        constraints_mod, cleanup = _load_constraints_with_fake_llguidance()
        self.addCleanup(cleanup)

        transitions = {(0, 1): 1}
        masks_by_state = {0: [0x02, 0], 1: [0, 0]}  # row 1 is empty
        matcher = _FakeMatcher(transitions, masks_by_state)
        ready = wire.ReadyEvent(1, 1024, False, 64, 4, (63,))

        constraint = constraints_mod.TokenConstraint(matcher, ready)
        constraint.bitmask = _TrackedBitmask(ready.mask_rows, 2)

        orig_fill = constraints_mod.fill_next_token_bitmask

        def fake_fill(m, bitmask, row):
            words = m._masks_by_state[m.state]
            dst = bitmask._raw[row]
            for i in range(bitmask.words_per_mask):
                dst[i] = words[i] if i < len(words) else 0

        constraints_mod.fill_next_token_bitmask = fake_fill
        try:
            with self.assertRaises(ConstraintError):
                constraint.masks((1,), (NO_PARENT,))
        finally:
            constraints_mod.fill_next_token_bitmask = orig_fill


class RuntimeSubmitMaskZeroCopyTest(unittest.TestCase):
    """MultiplexedRuntime._submit_mask serializes memoryview synchronously and
    releases it before _write_bytes and on error/cancellation paths."""

    def _make_runtime_stub(self):
        rt = object.__new__(MultiplexedRuntime)
        rt._mask_slots = threading.Semaphore(1)
        rt._mask_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(rt._mask_executor.shutdown, wait=True)
        return rt

    def test_submit_mask_releases_memoryview_before_write(self):
        rt = self._make_runtime_stub()
        buf = bytearray(array.array("I", [0x11223344, 0x55667788]).tobytes())
        returned_views = []
        written = []
        done_event = threading.Event()
        errors = []

        def provider(_event):
            mv = memoryview(buf)
            returned_views.append(mv)
            return mv, (1, 5)

        def fake_write(data, generation, *, call=None):
            # The memoryview MUST already be released before _write_bytes runs.
            mv = returned_views[0]
            with self.assertRaises(ValueError):
                _ = mv.c_contiguous
            written.append((bytes(data), generation))
            done_event.set()

        def fake_failed(_call, err):
            errors.append(err)
            done_event.set()

        rt._write_bytes = fake_write
        rt._mask_failed = fake_failed

        call = SimpleNamespace(
            request_id=3,
            generation=1,
            end_requested=False,
            done=False,
            mask_provider=provider,
        )
        event = wire.MaskRequestEvent(3, 10, 1, (42,), (NO_PARENT,))
        rt._submit_mask(call, event)
        self.assertTrue(done_event.wait(timeout=5.0))
        self.assertEqual(errors, [])
        self.assertEqual(len(written), 1)

        expected = bytes(
            wire.serialize_message(wire.MaskResponseFrame(3, 10, bytes(buf), (1, 5)))
        )
        self.assertEqual(written[0][0], expected)
        # Semaphore slot was released.
        self.assertTrue(rt._mask_slots.acquire(blocking=False))

    def test_submit_mask_releases_memoryview_on_length_mismatch(self):
        rt = self._make_runtime_stub()
        buf = bytearray(4)  # expected 8 bytes (2 rows * 1 word)
        returned_views = []
        done_event = threading.Event()
        errors = []

        def provider(_event):
            mv = memoryview(buf)
            returned_views.append(mv)
            return mv, ()

        def fake_failed(_call, err):
            errors.append(err)
            done_event.set()

        rt._write_bytes = lambda *a, **kw: self.fail("should not write on error")
        rt._mask_failed = fake_failed

        call = SimpleNamespace(
            request_id=4,
            generation=1,
            end_requested=False,
            done=False,
            mask_provider=provider,
        )
        event = wire.MaskRequestEvent(4, 11, 1, (42,), (NO_PARENT,))
        rt._submit_mask(call, event)
        self.assertTrue(done_event.wait(timeout=5.0))
        self.assertEqual(len(errors), 1)

        # Wait briefly for finally: to run after _mask_failed
        self.assertTrue(rt._mask_slots.acquire(timeout=5.0))
        with self.assertRaises(ValueError):
            _ = returned_views[0].c_contiguous


if __name__ == "__main__":
    unittest.main()
