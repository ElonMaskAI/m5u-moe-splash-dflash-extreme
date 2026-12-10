import contextlib
import http.client
import io
import json
import queue
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from server import connections, constraints, serve_options
from server import server as api
from server.chat_format import QWEN


class _FakeBackend:
    def __init__(self, ready=True):
        self._ready = ready

    def is_ready(self):
        return self._ready

    def refusal(self):
        return None


class _FakeLatencies:
    def observe(self, *_args, **_kwargs):
        pass

    @contextlib.contextmanager
    def measure(self, *_args, **_kwargs):
        yield


class _FakeApp:
    def __init__(self, ready=True):
        self.backend = _FakeBackend(ready=ready)
        self.latencies = _FakeLatencies()
        self.request_timeout = 30.0


class _ServerFixture:
    def __init__(
        self,
        *,
        ready=True,
        request_capacity=4,
        control_connection_capacity=4,
        allowed_origins=(),
        api_key=None,
    ):
        self.app = _FakeApp(ready=ready)

        class _BoundedFrontendServer(api.FrontendServer):
            pass

        _BoundedFrontendServer.control_connection_capacity = control_connection_capacity
        self.server = _BoundedFrontendServer(
            ("127.0.0.1", 0),
            self.app,
            request_capacity=request_capacity,
            allowed_origins=allowed_origins,
            api_key=api_key,
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    @property
    def address(self):
        return self.server.server_address

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _read_http_response(sock):
    """Read one HTTP/1.x response with Content-Length or EOF termination."""
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    header_bytes, sep, rest = bytes(buf).partition(b"\r\n\r\n")
    if not sep:
        return None, {}, b""
    lines = header_bytes.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    body = bytearray(rest)
    if "content-length" in headers:
        expected = int(headers["content-length"])
        while len(body) < expected:
            chunk = sock.recv(min(4096, expected - len(body)))
            if not chunk:
                break
            body.extend(chunk)
    else:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            body.extend(chunk)
    return status, headers, bytes(body)


def _wait_until(predicate, timeout=2.0, step=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


class KeepAliveTests(unittest.TestCase):
    def _start_server(self, **kwargs):
        fixture = _ServerFixture(**kwargs)
        self.addCleanup(fixture.close)
        return fixture

    def test_five_sequential_requests_reuse_one_tcp_connection_and_101st_closes(self):
        fixture = self._start_server()
        conn = http.client.HTTPConnection(*fixture.address, timeout=5)
        self.addCleanup(conn.close)

        first_fileno = None
        for index in range(1, 6):
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = json.loads(resp.read())
            self.assertEqual(resp.status, 200)
            self.assertEqual(body, {"status": "ok"})
            self.assertEqual(resp.getheader("Connection"), "keep-alive")
            self.assertEqual(
                resp.getheader("Keep-Alive"),
                f"timeout={int(api.HTTP_KEEPALIVE_TIMEOUT)}, "
                f"max={api.HTTP_KEEPALIVE_MAX_REQUESTS - index}",
            )
            if first_fileno is None:
                first_fileno = conn.sock.fileno()
            else:
                self.assertEqual(conn.sock.fileno(), first_fileno)

        # Continue on the same TCP connection up to HTTP_KEEPALIVE_MAX_REQUESTS (100).
        for index in range(6, api.HTTP_KEEPALIVE_MAX_REQUESTS + 1):
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)
            if index < api.HTTP_KEEPALIVE_MAX_REQUESTS:
                self.assertEqual(resp.getheader("Connection"), "keep-alive")
                self.assertEqual(conn.sock.fileno(), first_fileno)
            else:
                # 100th request is the final allowed request; server closes.
                self.assertEqual(resp.getheader("Connection"), "close")
                self.assertIsNone(resp.getheader("Keep-Alive"))

        # Verify on a raw socket that after 100 requests, a 101st request cannot reuse it.
        raw = socket.create_connection(fixture.address, timeout=5)
        self.addCleanup(raw.close)
        req = b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
        for index in range(1, api.HTTP_KEEPALIVE_MAX_REQUESTS + 1):
            raw.sendall(req)
            status, headers, _ = _read_http_response(raw)
            self.assertEqual(status, 200)
            if index < api.HTTP_KEEPALIVE_MAX_REQUESTS:
                self.assertEqual(headers.get("connection"), "keep-alive")
            else:
                self.assertEqual(headers.get("connection"), "close")
        # Server closed the connection after request 100; 101st sees EOF or error.
        try:
            raw.sendall(req)
            tail = raw.recv(4096)
            self.assertEqual(tail, b"")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def test_http10_connection_close_4xx_5xx_sse_and_unread_body_force_close(self):
        # 1. HTTP/1.0 (even with Connection: keep-alive) forces close.
        fixture = self._start_server(ready=False)
        with socket.create_connection(fixture.address, timeout=5) as sock:
            sock.sendall(
                b"GET /health HTTP/1.0\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n"
            )
            status, headers, _ = _read_http_response(sock)
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("connection"), "close")
            self.assertEqual(sock.recv(1024), b"")

        # 2. HTTP/1.1 with Connection: close forces close.
        with socket.create_connection(fixture.address, timeout=5) as sock:
            sock.sendall(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            status, headers, _ = _read_http_response(sock)
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("connection"), "close")
            self.assertEqual(sock.recv(1024), b"")

        # 3. 4xx response forces close.
        with socket.create_connection(fixture.address, timeout=5) as sock:
            sock.sendall(b"GET /does-not-exist HTTP/1.1\r\nHost: localhost\r\n\r\n")
            status, headers, _ = _read_http_response(sock)
            self.assertEqual(status, 404)
            self.assertEqual(headers.get("connection"), "close")
            self.assertEqual(sock.recv(1024), b"")

        # 4. 5xx response (/ready when not ready -> 503) forces close.
        with socket.create_connection(fixture.address, timeout=5) as sock:
            sock.sendall(b"GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n")
            status, headers, _ = _read_http_response(sock)
            self.assertEqual(status, 503)
            self.assertEqual(headers.get("connection"), "close")
            self.assertEqual(sock.recv(1024), b"")

        # 5. Unread body (POST refused with 415 before body is read) forces close
        #    and preserves half-close unread-body draining so client reads the 415.
        with socket.create_connection(fixture.address, timeout=5) as sock:
            body = b"x" * 1024
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: localhost\r\n"
                b"Content-Type: text/plain\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            status, headers, _ = _read_http_response(sock)
            self.assertEqual(status, 415)
            self.assertEqual(headers.get("connection"), "close")
            self.assertEqual(sock.recv(1024), b"")

        # 6. SSE (start_event_stream) forces Connection: close and close_connection=True.
        sse_route = api.Route(
            lambda handler: (handler.start_event_stream(), handler.sse({"ok": True})),
            public=True,
        )
        with mock.patch.dict(api.ROUTES, {("GET", "/_test_sse"): sse_route}):
            with socket.create_connection(fixture.address, timeout=5) as sock:
                sock.sendall(b"GET /_test_sse HTTP/1.1\r\nHost: localhost\r\n\r\n")
                status, headers, body = _read_http_response(sock)
                self.assertEqual(status, 200)
                self.assertEqual(headers.get("content-type"), "text/event-stream")
                self.assertEqual(headers.get("connection"), "close")
                self.assertIn(b'data: {"ok":true}\n\n', body)
                self.assertEqual(sock.recv(1024), b"")

    def test_idle_keepalive_preempted_under_full_slots_returns_200_not_503(self):
        # Total connection capacity = request_capacity (2) + control_connection_capacity (2) = 4.
        # KEEPALIVE_IDLE_RATIO_LIMIT = 0.5 -> at most 2 idle keep-alive connections.
        fixture = self._start_server(request_capacity=2, control_connection_capacity=2)
        self.assertEqual(fixture.server.connections.capacity, 4)

        # Open 2 keep-alive connections and complete 1 request on each so both enter IDLE_KEEPALIVE.
        idle_sockets = []
        for _ in range(2):
            sock = socket.create_connection(fixture.address, timeout=5)
            self.addCleanup(sock.close)
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            status, headers, _ = _read_http_response(sock)
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("connection"), "keep-alive")
            idle_sockets.append(sock)

        self.assertTrue(
            _wait_until(
                lambda: sum(
                    1
                    for state in fixture.server.connections.holders.values()
                    if state == connections.ConnectionSlots.IDLE_KEEPALIVE
                )
                == 2
            ),
            "expected 2 connections to enter IDLE_KEEPALIVE",
        )
        self.assertFalse(fixture.server.connections.can_keep_alive())

        # Occupy the remaining 2 slots with active requests blocked on a gate.
        entered = threading.Event()
        entered_count = 0
        entered_lock = threading.Lock()
        release = threading.Event()

        def _slow_handler(handler):
            nonlocal entered_count
            with entered_lock:
                entered_count += 1
                if entered_count == 2:
                    entered.set()
            release.wait(timeout=5)
            handler.send_json(200, {"slow": True})

        slow_route = api.Route(_slow_handler, public=True)
        with mock.patch.dict(api.ROUTES, {("GET", "/_test_slow"): slow_route}):
            active_sockets = []
            for _ in range(2):
                sock = socket.create_connection(fixture.address, timeout=5)
                self.addCleanup(sock.close)
                sock.sendall(b"GET /_test_slow HTTP/1.1\r\nHost: localhost\r\n\r\n")
                active_sockets.append(sock)

            self.assertTrue(entered.wait(timeout=5), "2 active requests did not start")
            # All 4 slots are now occupied: 2 IDLE_KEEPALIVE + 2 SERVING.
            self.assertEqual(fixture.server.connections.stats()["active"], 4)

            # A 5th request arrives: must preempt the oldest IDLE_KEEPALIVE connection
            # (idle_sockets[0]) without sending 503, and return 200!
            burst = socket.create_connection(fixture.address, timeout=5)
            self.addCleanup(burst.close)
            burst.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            status, _, body = _read_http_response(burst)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), {"status": "ok"})

            # The oldest idle keep-alive socket must have been closed without 503.
            idle_sockets[0].settimeout(2)
            evicted_data = idle_sockets[0].recv(4096)
            self.assertEqual(evicted_data, b"")

            release.set()
            for sock in active_sockets:
                status, _, _ = _read_http_response(sock)
                self.assertEqual(status, 200)

    def test_no_cors_origin_leakage_across_keepalive_requests(self):
        fixture = self._start_server(
            allowed_origins=(
                serve_options.parse_allowed_origin("https://allowed.example"),
                serve_options.parse_allowed_origin("https://other.example"),
            )
        )
        conn = http.client.HTTPConnection(*fixture.address, timeout=5)
        self.addCleanup(conn.close)

        sequence = [
            ({"Origin": "https://allowed.example"}, "https://allowed.example"),
            ({}, None),
            ({"Origin": "https://other.example"}, "https://other.example"),
            ({}, None),
            ({"Origin": "https://allowed.example"}, "https://allowed.example"),
        ]
        first_fileno = None
        for req_headers, expected_origin in sequence:
            conn.request("GET", "/health", headers=req_headers)
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("Connection"), "keep-alive")
            self.assertEqual(
                resp.getheader("Access-Control-Allow-Origin"), expected_origin
            )
            if first_fileno is None:
                first_fileno = conn.sock.fileno()
            else:
                self.assertEqual(conn.sock.fileno(), first_fileno)

    def test_client_disconnected_does_not_consume_pipelined_bytes(self):
        local, peer = socket.socketpair()
        self.addCleanup(local.close)
        self.addCleanup(peer.close)
        handler = object.__new__(api.FrontendHandler)
        handler.connection = local

        # Still open with no data -> not disconnected.
        self.assertFalse(handler.client_disconnected())

        # Pipelined next HTTP request arrives -> must NOT be consumed!
        pipelined = b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
        peer.sendall(pipelined)
        self.assertFalse(handler.client_disconnected())
        self.assertFalse(handler.client_disconnected())
        self.assertEqual(local.recv(len(pipelined)), pipelined)

        # Peer closes cleanly with no buffered bytes -> disconnected.
        peer.close()
        self.assertTrue(handler.client_disconnected())

    def test_client_disconnected_returns_true_on_pollhup_with_trailing_unread_bytes(self):
        local, peer = socket.socketpair()
        self.addCleanup(local.close)
        self.addCleanup(peer.close)
        handler = object.__new__(api.FrontendHandler)
        handler.connection = local

        # Pipelined bytes while peer remains open: not disconnected and bytes stay unread.
        pipelined = b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
        peer.sendall(pipelined)
        self.assertFalse(handler.client_disconnected())
        self.assertEqual(
            local.recv(len(pipelined), socket.MSG_PEEK),
            pipelined,
        )

        # Peer sends trailing unread bytes and closes without server draining them:
        # POLLHUP must immediately report disconnected without consuming the buffer.
        trailing = b"TRAILING"
        peer.sendall(trailing)
        peer.close()
        self.assertTrue(handler.client_disconnected())
        self.assertEqual(local.recv(len(pipelined) + len(trailing)), pipelined + trailing)

    def test_token_constraint_matcher_lock_serializes_masks_and_finish(self):
        in_flight = 0
        max_in_flight = 0
        state_lock = threading.Lock()
        masks_entered = threading.Event()
        release_masks = threading.Event()
        finish_completed = threading.Event()
        consumed = []

        class _FakeMatcher:
            def consume_tokens(self, token_ids):
                nonlocal in_flight, max_in_flight
                with state_lock:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                try:
                    consumed.append(tuple(token_ids))
                    return True
                finally:
                    with state_lock:
                        in_flight -= 1

            def compute_ff_tokens(self):
                return ()

        ready = SimpleNamespace(
            vocabulary_size=32,
            stop_token_ids=(0,),
            mask_rows=2,
        )
        constraint = constraints.TokenConstraint(_FakeMatcher(), ready)
        self.assertTrue(hasattr(constraint, "_matcher_lock"))
        self.assertTrue(callable(getattr(constraint._matcher_lock, "acquire", None)))
        self.assertTrue(callable(getattr(constraint._matcher_lock, "release", None)))

        def _fake_fill(_matcher, bitmask, row):
            nonlocal in_flight, max_in_flight
            with state_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                bitmask[row, 0] = 1
                masks_entered.set()
                release_masks.wait(timeout=5)
            finally:
                with state_lock:
                    in_flight -= 1

        errors = []

        def _run_masks():
            try:
                constraint.masks((), ())
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        def _run_finish():
            try:
                constraint.finish()
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)
            finally:
                finish_completed.set()

        with mock.patch.object(constraints, "fill_next_token_bitmask", _fake_fill):
            t_masks = threading.Thread(target=_run_masks)
            t_masks.start()
            self.assertTrue(masks_entered.wait(timeout=5), "masks() did not start")

            constraint.commit((1,))
            t_finish = threading.Thread(target=_run_finish)
            t_finish.start()

            # finish() must block on _matcher_lock while masks() holds it.
            self.assertFalse(finish_completed.wait(timeout=0.05))
            self.assertEqual(consumed, [])

            release_masks.set()
            t_masks.join(timeout=5)
            t_finish.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertTrue(finish_completed.is_set())
        self.assertEqual(max_in_flight, 1)
        self.assertEqual(consumed, [(1,)])

    def test_idle_keepalive_connection_closes_cleanly_on_timeout(self):
        fixture = self._start_server()
        with mock.patch.object(api, "HTTP_KEEPALIVE_TIMEOUT", 0.15):
            with socket.create_connection(fixture.address, timeout=5) as sock:
                sock.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                status, headers, _ = _read_http_response(sock)
                self.assertEqual(status, 200)
                self.assertEqual(headers.get("connection"), "keep-alive")
                # Wait for idle timeout; server closes cleanly with EOF (no 408).
                sock.settimeout(2.0)
                self.assertEqual(sock.recv(4096), b"")
        self.assertTrue(
            _wait_until(lambda: fixture.server.connections.stats()["active"] == 0),
            "timed-out keep-alive connection did not release its slot",
        )


class _CountingWriter(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.write_calls = 0
        self.flush_calls = 0

    def write(self, data):
        self.write_calls += 1
        return super().write(data)

    def flush(self):
        self.flush_calls += 1
        return super().flush()


class SSEBatchingTests(unittest.TestCase):
    def _make_handler(self, *, disconnected=False):
        handler = object.__new__(api.FrontendHandler)
        handler.wfile = _CountingWriter()
        handler._last_sse_write = time.monotonic()
        handler._last_disconnect_check = handler._last_sse_write
        handler._sse_buffer = None
        handler.response_started = True
        handler.disconnect_calls = 0

        def _check():
            handler.disconnect_calls += 1
            return disconnected() if callable(disconnected) else disconnected

        handler.client_disconnected = _check
        handler.server = SimpleNamespace(
            app=SimpleNamespace(backend=SimpleNamespace(cancel=mock.Mock()))
        )
        return handler

    def _make_job(self, events):
        q = queue.Queue()
        for item in events:
            q.put(item)
        return SimpleNamespace(
            public_id="batch-test",
            thinking=False,
            tool_policy=None,
            reasoning=None,
            may_call_tools=False,
            chat_format=QWEN,
            response_validator=None,
            deadline=time.monotonic() + 30.0,
            events=q,
        )

    def test_next_event_skips_disconnect_poll_for_queued_tokens_and_checks_on_idle(self):
        handler = self._make_handler()
        job = self._make_job([("text", "a"), ("text", "b"), ("text", "c")])
        for expected in ("a", "b", "c"):
            self.assertEqual(handler.next_event(job), ("text", expected))
        # All three queued events arrived within CLIENT_DISCONNECT_POLL: zero polls.
        self.assertEqual(handler.disconnect_calls, 0)

        # Queue is now empty; blocking timeout triggers disconnect check.
        disconnected = [False]

        def _disconnect_on_second():
            disconnected[0] = not disconnected[0]
            return not disconnected[0]

        handler2 = self._make_handler(disconnected=_disconnect_on_second)
        empty_job = self._make_job([])
        with mock.patch.object(api, "CLIENT_DISCONNECT_POLL", 0.01):
            with self.assertRaises(ConnectionResetError):
                handler2.next_event(empty_job)
        self.assertGreaterEqual(handler2.disconnect_calls, 1)
        handler2.server.app.backend.cancel.assert_called_once_with(empty_job)

    def test_streaming_collect_coalesces_queued_text_events_into_single_flush(self):
        handler = self._make_handler()
        done_result = SimpleNamespace(reason="stop", stop_sequence=None)
        job = self._make_job(
            [
                ("text", "Hello"),
                ("text", " "),
                ("text", "world"),
                ("text", "!"),
                ("done", done_result),
            ]
        )
        collected = handler.collect(
            job,
            on_text=lambda field, text: handler.sse({field: text}),
            streaming=True,
        )
        self.assertIs(collected.result, done_result)
        self.assertEqual(collected.content, "Hello world!")
        # All 4 queued text events coalesced into ONE write + ONE flush.
        self.assertEqual(handler.wfile.write_calls, 1)
        self.assertEqual(handler.wfile.flush_calls, 1)
        self.assertEqual(handler.disconnect_calls, 0)
        # Exact SSE framing preserved for every chunk.
        raw = handler.wfile.getvalue().decode("utf-8")
        frames = [frame for frame in raw.split("\n\n") if frame]
        self.assertEqual(
            [json.loads(frame.removeprefix("data: ")) for frame in frames],
            [
                {"content": "Hello"},
                {"content": " "},
                {"content": "world"},
                {"content": "!"},
            ],
        )

    def test_streaming_collect_flushes_text_before_raising_queued_error(self):
        handler = self._make_handler()
        err = api.APIError(500, "boom", "internal_server_error")
        job = self._make_job(
            [
                ("text", "part1"),
                ("text", "part2"),
                ("error", err),
            ]
        )
        with self.assertRaises(api.APIError) as ctx:
            handler.collect(
                job,
                on_text=lambda field, text: handler.sse({field: text}),
                streaming=True,
            )
        self.assertIs(ctx.exception, err)
        # Buffered text frames were flushed before the error was raised, and
        # _sse_buffer was cleanly reset.
        self.assertIsNone(handler._sse_buffer)
        self.assertEqual(handler.wfile.write_calls, 1)
        self.assertEqual(handler.wfile.flush_calls, 1)
        raw = handler.wfile.getvalue().decode("utf-8")
        frames = [frame for frame in raw.split("\n\n") if frame]
        self.assertEqual(
            [json.loads(frame.removeprefix("data: ")) for frame in frames],
            [{"content": "part1"}, {"content": "part2"}],
        )

    def test_streaming_collect_works_with_get_only_queue_double(self):
        handler = self._make_handler()
        done_result = SimpleNamespace(reason="stop", stop_sequence=None)
        events = iter([("text", "a"), ("text", "b"), ("done", done_result)])
        job = SimpleNamespace(
            public_id="get-only",
            thinking=False,
            tool_policy=None,
            reasoning=None,
            may_call_tools=False,
            chat_format=QWEN,
            response_validator=None,
            deadline=time.monotonic() + 30.0,
            events=SimpleNamespace(get=lambda **_: next(events)),
        )
        collected = handler.collect(
            job,
            on_text=lambda field, text: handler.sse({field: text}),
            streaming=True,
        )
        self.assertIs(collected.result, done_result)
        self.assertEqual(collected.content, "ab")
        self.assertEqual(handler.wfile.flush_calls, 2)


if __name__ == "__main__":
    unittest.main()
