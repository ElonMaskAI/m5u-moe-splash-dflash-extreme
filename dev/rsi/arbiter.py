"""Batch-barrier resource arbiter and crash-safe lease manager (DR-001)."""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from .ledger import utc_now_iso

_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VM_STAT_PAGE_SIZE_RE = re.compile(r"page size of (\d+) bytes")
_VM_STAT_WIRED_RE = re.compile(r"Pages wired down:\s+(\d+)")
_RIVAL_ENGINE_PATTERN = (
    r"serve-native|server\.server|serve_splash|decode-profile|"
    r"llama-server|mlx_lm\.server|omlx[[:space:]]+serve"
)
_METAL_FAULT_PATTERNS = (
    "metal command timeout",
    "mtlcommandbuffer",
    "gpu hang",
    "iogpumetal",
    "commandabandoned",
    "execution of the command buffer was aborted",
    "metal fault",
)


class ArbiterState(StrEnum):
    THINK_BUILD = "THINK_BUILD"
    BARRIER_DRAIN = "BARRIER_DRAIN"
    EXCLUSIVE_MEASURE = "EXCLUSIVE_MEASURE"
    RECOVER_8000 = "RECOVER_8000"


class CandidateStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    ABORTED = "ABORTED"


class ArbiterRecoveryError(RuntimeError):
    """Raised when :8000 fails to recover back to HTTP 200 OK."""


@dataclass(slots=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    metal_fault: bool = False


class CommandRunner(Protocol):
    """Injectable OS command runner for unit-testing arbiter transitions safely."""

    def run(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult: ...

    def run_isolated_candidate(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult: ...


class HealthProbe(Protocol):
    """Injectable HTTP health check probe."""

    def check_health(self, url: str, timeout_s: float = 2.0) -> int: ...


class LockProbe(Protocol):
    """Injectable non-blocking flock probe for serve lockfiles."""

    def is_lock_free(self, path: Path) -> bool: ...


class SubprocessCommandRunner:
    """Real OS runner always passing close_fds=True and isolating candidate pgids."""

    def __init__(
        self,
        *,
        killpg_fn: Callable[[int, int], None] = os.killpg,
        grace_s: float = 0.5,
    ) -> None:
        self._killpg = killpg_fn
        self._grace_s = grace_s

    def run(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        merged_env = {**os.environ, **env} if env is not None else None
        try:
            proc = subprocess.run(
                list(cmd),
                cwd=str(cwd) if cwd is not None else None,
                env=merged_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                close_fds=True,
            )
            return CommandResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return CommandResult(
                returncode=-signal.SIGTERM,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
            )

    def run_isolated_candidate(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        merged_env = {**os.environ, **env} if env is not None else None
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            close_fds=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
            return CommandResult(
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
            )
        except subprocess.TimeoutExpired:
            try:
                pgid = os.getpgid(proc.pid)
            except ProcessLookupError:
                pgid = proc.pid
            try:
                self._killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = proc.communicate(timeout=self._grace_s)
            except subprocess.TimeoutExpired:
                try:
                    self._killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
            return CommandResult(
                returncode=-signal.SIGKILL,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
            )


class UrllibHealthProbe:
    """Default HTTP probe returning status code or 0 on transport failure."""

    def check_health(self, url: str, timeout_s: float = 2.0) -> int:
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                return int(getattr(resp, "status", 0) or 0)
        except urllib.error.HTTPError as exc:
            return int(exc.code)
        except Exception:
            return 0


class FlockProbe:
    """Default non-blocking advisory flock checker (never calls os.replace)."""

    def is_lock_free(self, path: Path) -> bool:
        if not path.exists():
            return True
        with path.open("a+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            finally:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        return True


def _validate_c04_command(cmd: Sequence[str], branch: str) -> None:
    if branch.strip() == "main":
        raise ValueError("C-04 violation: queued branch must never be main")
    joined = " ".join(cmd).lower()
    if "wrangler" in joined:
        raise ValueError("C-04 violation: queued command must never invoke wrangler")
    if re.search(r"\bgit\s+push\b", joined):
        raise ValueError("C-04 violation: queued command must never run git push")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a regular JSON snapshot (NEVER used on active lockfiles)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def detect_metal_fault(result: CommandResult) -> bool:
    if result.metal_fault:
        return True
    if result.returncode in (-6, -10, -11, 134, 138, 139):
        return True
    combined = f"{result.stdout}\n{result.stderr}".lower()
    return any(pattern in combined for pattern in _METAL_FAULT_PATTERNS)


def parse_vm_stat_wired_gib(stdout: str) -> float:
    page_match = _VM_STAT_PAGE_SIZE_RE.search(stdout)
    wired_match = _VM_STAT_WIRED_RE.search(stdout)
    page_size = int(page_match.group(1)) if page_match else 16384
    wired_pages = int(wired_match.group(1)) if wired_match else 0
    return round(wired_pages * page_size / (1024**3), 2)


@dataclass(slots=True)
class EvalCandidate:
    candidate_id: str
    hypothesis_id: str
    branch: str
    command: list[str] = field(default_factory=list)
    worktree_path: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 600.0
    status: str = CandidateStatus.QUEUED.value
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    attempts: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "hypothesis_id": self.hypothesis_id,
            "branch": self.branch,
            "command": list(self.command),
            "worktree_path": self.worktree_path,
            "env": dict(self.env),
            "timeout_s": self.timeout_s,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "attempts": self.attempts,
            "result": self.result,
            "error": self.error,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalCandidate:
        return cls(
            candidate_id=str(data["candidate_id"]),
            hypothesis_id=str(data.get("hypothesis_id", "")),
            branch=str(data.get("branch", "")),
            command=[str(arg) for arg in (data.get("command") or [])],
            worktree_path=(
                str(data["worktree_path"])
                if data.get("worktree_path") is not None
                else None
            ),
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            timeout_s=float(data.get("timeout_s", 600.0)),
            status=str(data.get("status", CandidateStatus.QUEUED.value)),
            created_at=str(data.get("created_at") or utc_now_iso()),
            updated_at=str(data.get("updated_at") or utc_now_iso()),
            attempts=int(data.get("attempts", 0)),
            result=(
                dict(data["result"]) if isinstance(data.get("result"), Mapping) else None
            ),
            error=str(data["error"]) if data.get("error") is not None else None,
            meta=dict(data.get("meta") or {}),
        )


class EvalQueue:
    """Crash-safe persistent queue of candidate evaluations under audit/.rsi-queue/."""

    DEFAULT_DIR = Path("audit/.rsi-queue")

    def __init__(self, queue_dir: str | Path = DEFAULT_DIR) -> None:
        self.queue_dir = Path(queue_dir)

    def _item_path(self, candidate_id: str) -> Path:
        if not candidate_id or not _ID_RE.fullmatch(candidate_id):
            raise ValueError(f"Invalid candidate_id: {candidate_id!r}")
        return self.queue_dir / f"{candidate_id}.json"

    def enqueue(self, candidate: EvalCandidate | Mapping[str, Any]) -> EvalCandidate:
        item = (
            candidate
            if isinstance(candidate, EvalCandidate)
            else EvalCandidate.from_dict(candidate)
        )
        _validate_c04_command(item.command, item.branch)
        path = self._item_path(item.candidate_id)
        if path.exists():
            raise FileExistsError(f"Candidate {item.candidate_id!r} already queued")
        item.status = CandidateStatus.QUEUED.value
        item.updated_at = utc_now_iso()
        _atomic_write_json(path, item.to_dict())
        return item

    def get(self, candidate_id: str) -> EvalCandidate | None:
        path = self._item_path(candidate_id)
        if not path.exists():
            return None
        return EvalCandidate.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list_all(self) -> list[EvalCandidate]:
        if not self.queue_dir.is_dir():
            return []
        items: list[EvalCandidate] = []
        for path in sorted(self.queue_dir.glob("*.json")):
            if path.name.startswith("."):
                continue
            items.append(
                EvalCandidate.from_dict(json.loads(path.read_text(encoding="utf-8")))
            )
        items.sort(key=lambda c: (c.created_at, c.candidate_id))
        return items

    def list_queued(self) -> list[EvalCandidate]:
        return [
            item
            for item in self.list_all()
            if item.status == CandidateStatus.QUEUED.value
        ]

    def mark_status(
        self,
        candidate_id: str,
        status: CandidateStatus | str,
        *,
        result: Mapping[str, Any] | None = None,
        error: str | None = None,
        increment_attempt: bool = False,
    ) -> EvalCandidate:
        path = self._item_path(candidate_id)
        if not path.exists():
            raise KeyError(f"Unknown candidate {candidate_id!r}")
        item = EvalCandidate.from_dict(json.loads(path.read_text(encoding="utf-8")))
        item.status = CandidateStatus(status).value
        item.updated_at = utc_now_iso()
        if increment_attempt:
            item.attempts += 1
        if result is not None:
            item.result = dict(result)
        if error is not None:
            item.error = error
        _atomic_write_json(path, item.to_dict())
        return item

    def recover_running(self) -> list[str]:
        """Revert any RUNNING candidate back to QUEUED after an unclean termination."""
        recovered: list[str] = []
        for item in self.list_all():
            if item.status == CandidateStatus.RUNNING.value:
                self.mark_status(
                    item.candidate_id,
                    CandidateStatus.QUEUED,
                    error="Recovered from RUNNING after arbiter interruption",
                )
                recovered.append(item.candidate_id)
        return recovered


@dataclass(slots=True)
class SoloReadinessStatus:
    ready: bool
    launchd_absent: bool
    lock_free: bool
    zero_rival_engines: bool
    wired_ram_ok: bool
    wired_gib: float
    rival_lines: list[str] = field(default_factory=list)
    busy_locks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "launchd_absent": self.launchd_absent,
            "lock_free": self.lock_free,
            "zero_rival_engines": self.zero_rival_engines,
            "wired_ram_ok": self.wired_ram_ok,
            "wired_gib": self.wired_gib,
            "rival_lines": list(self.rival_lines),
            "busy_locks": list(self.busy_locks),
        }


@dataclass(slots=True)
class ArbiterConfig:
    repo_root: Path = field(default_factory=lambda: Path(".").resolve())
    state_path: Path = field(default_factory=lambda: Path("audit/.rsi-arbiter.json"))
    queue_dir: Path = field(default_factory=lambda: Path("audit/.rsi-queue"))
    lease_path: Path = field(
        default_factory=lambda: Path.home() / ".config" / "splash-rsi" / "arbiter.lease"
    )
    launch_agent_label: str = "com.ultra.splash-studio"
    launch_agent_plist: Path = field(
        default_factory=lambda: (
            Path.home() / "Library" / "LaunchAgents" / "com.ultra.splash-studio.plist"
        )
    )
    serve_lock_paths: tuple[Path, ...] = field(default_factory=tuple)
    health_url: str = "http://127.0.0.1:8000/health"
    wired_ram_threshold_gib: float = 16.0
    drain_wait_timeout_s: float = 45.0
    drain_poll_interval_s: float = 0.5
    bootstrap_backoff_s: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
    health_wait_timeout_s: float = 180.0
    health_poll_interval_s: float = 1.0
    max_consecutive_metal_faults: int = 2

    def resolved_serve_locks(self) -> tuple[Path, ...]:
        if self.serve_lock_paths:
            return self.serve_lock_paths
        return (
            self.repo_root / "build" / "runtime" / "serve-8000.lock",
            Path.home() / "Library" / "Application Support" / "Splash" / "runtime" / "serve-8000.lock",
        )


@dataclass(slots=True)
class ArbiterSnapshot:
    state: str = ArbiterState.THINK_BUILD.value
    updated_at: str = field(default_factory=utc_now_iso)
    consecutive_metal_faults: int = 0
    circuit_breaker_tripped: bool = False
    active_candidate_id: str | None = None
    last_error: str | None = None
    last_recovery_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "updated_at": self.updated_at,
            "consecutive_metal_faults": self.consecutive_metal_faults,
            "circuit_breaker_tripped": self.circuit_breaker_tripped,
            "active_candidate_id": self.active_candidate_id,
            "last_error": self.last_error,
            "last_recovery_at": self.last_recovery_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArbiterSnapshot:
        return cls(
            state=str(data.get("state", ArbiterState.THINK_BUILD.value)),
            updated_at=str(data.get("updated_at") or utc_now_iso()),
            consecutive_metal_faults=int(data.get("consecutive_metal_faults", 0)),
            circuit_breaker_tripped=bool(data.get("circuit_breaker_tripped", False)),
            active_candidate_id=(
                str(data["active_candidate_id"])
                if data.get("active_candidate_id") is not None
                else None
            ),
            last_error=(
                str(data["last_error"]) if data.get("last_error") is not None else None
            ),
            last_recovery_at=(
                str(data["last_recovery_at"])
                if data.get("last_recovery_at") is not None
                else None
            ),
        )


class LeaseFile:
    """In-place flock lease file (never rotated with os.replace while held)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: Any | None = None
        self.previous_payload: dict[str, Any] = {}

    def acquire(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise RuntimeError(f"Arbiter lease already held at {self.path}") from exc
        except Exception:
            handle.close()
            raise

        handle.seek(0)
        raw = handle.read().strip()
        prev: dict[str, Any] = {}
        if raw:
            try:
                loaded = json.loads(raw)
                if isinstance(loaded, dict):
                    prev = loaded
            except json.JSONDecodeError:
                prev = {"corrupt": True}
        self.previous_payload = prev
        self._handle = handle
        self.update(payload)
        return prev

    def update(self, payload: Mapping[str, Any]) -> None:
        if self._handle is None:
            raise RuntimeError("LeaseFile is not currently acquired")
        self._handle.seek(0)
        self._handle.truncate()
        json.dump(payload, self._handle, sort_keys=True)
        self._handle.write("\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def release(self, final_state: str = ArbiterState.THINK_BUILD.value) -> None:
        if self._handle is None:
            return
        try:
            self.update(
                {
                    "active": False,
                    "pid": os.getpid(),
                    "state": final_state,
                    "released_at": utc_now_iso(),
                }
            )
        finally:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._handle.close()
                self._handle = None

    def read_unmanaged(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        try:
            loaded = json.loads(raw)
            return loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            return {"corrupt": True}


class ArbiterFSM:
    """4-state batch-barrier arbiter protecting 170 GiB :8000 vs solo benchmarks."""

    def __init__(
        self,
        config: ArbiterConfig | None = None,
        *,
        runner: CommandRunner | None = None,
        health_probe: HealthProbe | None = None,
        lock_probe: LockProbe | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        uid_fn: Callable[[], int] = os.getuid,
    ) -> None:
        self.config = config or ArbiterConfig()
        self.queue = EvalQueue(self.config.queue_dir)
        self.lease = LeaseFile(self.config.lease_path)
        self._runner: CommandRunner = runner or SubprocessCommandRunner()
        self._health: HealthProbe = health_probe or UrllibHealthProbe()
        self._locks: LockProbe = lock_probe or FlockProbe()
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._uid_fn = uid_fn
        self._snapshot = self._load_snapshot()

    def _load_snapshot(self) -> ArbiterSnapshot:
        if not self.config.state_path.exists():
            return ArbiterSnapshot()
        data = json.loads(self.config.state_path.read_text(encoding="utf-8"))
        return ArbiterSnapshot.from_dict(data)

    def _persist_snapshot(self) -> None:
        self._snapshot.updated_at = utc_now_iso()
        _atomic_write_json(self.config.state_path, self._snapshot.to_dict())
        if self.lease._handle is not None:
            self.lease.update(
                {
                    "active": self._snapshot.state != ArbiterState.THINK_BUILD.value,
                    "pid": os.getpid(),
                    "state": self._snapshot.state,
                    "active_candidate_id": self._snapshot.active_candidate_id,
                    "updated_at": self._snapshot.updated_at,
                }
            )

    def _transition(self, target: ArbiterState, *, error: str | None = None) -> None:
        self._snapshot.state = target.value
        if error is not None:
            self._snapshot.last_error = error
        self._persist_snapshot()

    @property
    def state(self) -> ArbiterState:
        return ArbiterState(self._snapshot.state)

    @property
    def snapshot(self) -> ArbiterSnapshot:
        return self._snapshot

    def check_solo_readiness(self) -> SoloReadinessStatus:
        """Verify 4-part solo GPU readiness before entering EXCLUSIVE_MEASURE."""
        uid = self._uid_fn()
        print_res = self._runner.run(
            ["launchctl", "print", f"gui/{uid}/{self.config.launch_agent_label}"]
        )
        launchd_absent = print_res.returncode != 0

        busy_locks: list[str] = []
        for lock_path in self.config.resolved_serve_locks():
            if not self._locks.is_lock_free(lock_path):
                busy_locks.append(str(lock_path))
        lock_free = len(busy_locks) == 0

        pgrep_res = self._runner.run(["pgrep", "-fl", _RIVAL_ENGINE_PATTERN])
        own_pid = str(os.getpid())
        rival_lines = [
            line.strip()
            for line in pgrep_res.stdout.splitlines()
            if line.strip() and not line.strip().startswith(f"{own_pid} ")
        ]
        zero_rivals = len(rival_lines) == 0

        vm_res = self._runner.run(["vm_stat"])
        wired_gib = parse_vm_stat_wired_gib(vm_res.stdout)
        wired_ok = wired_gib <= self.config.wired_ram_threshold_gib

        ready = launchd_absent and lock_free and zero_rivals and wired_ok
        return SoloReadinessStatus(
            ready=ready,
            launchd_absent=launchd_absent,
            lock_free=lock_free,
            zero_rival_engines=zero_rivals,
            wired_ram_ok=wired_ok,
            wired_gib=wired_gib,
            rival_lines=rival_lines,
            busy_locks=busy_locks,
        )

    def _unload_8000_and_wait(self) -> SoloReadinessStatus:
        uid = self._uid_fn()
        probe = self._runner.run(
            ["launchctl", "print", f"gui/{uid}/{self.config.launch_agent_label}"]
        )
        if probe.returncode == 0:
            self._runner.run(
                [
                    "launchctl",
                    "bootout",
                    f"gui/{uid}",
                    str(self.config.launch_agent_plist),
                ]
            )
        deadline = self._monotonic() + self.config.drain_wait_timeout_s
        status = self.check_solo_readiness()
        while not status.ready and self._monotonic() < deadline:
            self._sleep(self.config.drain_poll_interval_s)
            status = self.check_solo_readiness()
        if not status.ready:
            raise RuntimeError(
                "4-part solo readiness check failed before EXCLUSIVE_MEASURE: "
                + json.dumps(status.to_dict(), sort_keys=True)
            )
        return status

    @staticmethod
    def _is_retryable_launchd_error(result: CommandResult) -> bool:
        if result.returncode in (36, 5):
            return True
        text = result.stderr.lower()
        return any(
            token in text
            for token in (
                "operation now in progress",
                "input/output error",
                "error 36",
                "error 5",
                ": 36",
                ": 5",
            )
        )

    def _restore_8000(self) -> None:
        self._transition(ArbiterState.RECOVER_8000)
        uid = self._uid_fn()
        bootstrap_cmd = [
            "launchctl",
            "bootstrap",
            f"gui/{uid}",
            str(self.config.launch_agent_plist),
        ]

        last_bootstrap: CommandResult | None = None
        delays = list(self.config.bootstrap_backoff_s)
        for attempt in range(len(delays) + 1):
            print_res = self._runner.run(
                ["launchctl", "print", f"gui/{uid}/{self.config.launch_agent_label}"]
            )
            if print_res.returncode == 0:
                break
            boot_res = self._runner.run(bootstrap_cmd)
            last_bootstrap = boot_res
            if boot_res.returncode == 0:
                break
            if attempt < len(delays) and self._is_retryable_launchd_error(boot_res):
                self._sleep(delays[attempt])
                continue
            if self._health.check_health(self.config.health_url) == 200:
                break
            if attempt < len(delays):
                self._sleep(delays[attempt])

        deadline = self._monotonic() + self.config.health_wait_timeout_s
        while True:
            code = self._health.check_health(self.config.health_url)
            if code == 200:
                self._snapshot.last_recovery_at = utc_now_iso()
                self._snapshot.last_error = None
                self._transition(ArbiterState.THINK_BUILD)
                return
            if self._monotonic() >= deadline:
                detail = (
                    f"bootstrap rc={last_bootstrap.returncode} stderr={last_bootstrap.stderr!r}"
                    if last_bootstrap is not None
                    else "service loaded"
                )
                msg = f"Timed out waiting for :8000 /health == 200 (last code={code}; {detail})"
                self._snapshot.last_error = msg
                self._persist_snapshot()
                raise ArbiterRecoveryError(msg)
            self._sleep(self.config.health_poll_interval_s)

    def recover(self) -> dict[str, Any]:
        """Recover from a crash lease or interrupted state and restore :8000."""
        prev_lease = self.lease.acquire(
            {
                "active": True,
                "pid": os.getpid(),
                "state": self._snapshot.state,
                "started_at": utc_now_iso(),
            }
        )
        try:
            recovered_ids = self.queue.recover_running()
            dirty_lease = bool(prev_lease.get("active"))
            needs_restore = (
                self.state != ArbiterState.THINK_BUILD
                or dirty_lease
                or bool(recovered_ids)
                or self._health.check_health(self.config.health_url) != 200
            )
            self._snapshot.active_candidate_id = None
            if needs_restore:
                self._restore_8000()
            else:
                self._transition(ArbiterState.THINK_BUILD)
            return {
                "recovered_candidates": recovered_ids,
                "dirty_lease_detected": dirty_lease,
                "restored_8000": needs_restore,
                "state": self.state.value,
            }
        finally:
            self.lease.release(final_state=self.state.value)

    def drain(self, *, max_batch: int | None = None) -> dict[str, Any]:
        """Drain queued candidates in one exclusive GPU window and always restore :8000."""
        prev_lease = self.lease.acquire(
            {
                "active": True,
                "pid": os.getpid(),
                "state": self._snapshot.state,
                "started_at": utc_now_iso(),
            }
        )
        processed: list[dict[str, Any]] = []
        circuit_breaker_tripped = False
        try:
            recovered_ids = self.queue.recover_running()
            queued = self.queue.list_queued()
            if max_batch is not None:
                queued = queued[:max_batch]
            if not queued:
                if prev_lease.get("active") or self.state != ArbiterState.THINK_BUILD:
                    self._restore_8000()
                return {
                    "processed": processed,
                    "recovered_candidates": recovered_ids,
                    "circuit_breaker_tripped": False,
                    "state": self.state.value,
                }

            self._snapshot.circuit_breaker_tripped = False
            self._transition(ArbiterState.BARRIER_DRAIN)
            try:
                self._unload_8000_and_wait()
                self._transition(ArbiterState.EXCLUSIVE_MEASURE)

                for item in queued:
                    _validate_c04_command(item.command, item.branch)
                    self._snapshot.active_candidate_id = item.candidate_id
                    self.queue.mark_status(
                        item.candidate_id,
                        CandidateStatus.RUNNING,
                        increment_attempt=True,
                    )
                    self._persist_snapshot()

                    cwd = Path(item.worktree_path) if item.worktree_path else self.config.repo_root
                    res = self._runner.run_isolated_candidate(
                        item.command,
                        cwd=cwd,
                        env=item.env or None,
                        timeout_s=item.timeout_s,
                    )
                    metal_fault = detect_metal_fault(res)

                    if metal_fault:
                        self._snapshot.consecutive_metal_faults += 1
                        status = CandidateStatus.FAILED
                        err = f"Metal fault detected (rc={res.returncode}, timed_out={res.timed_out})"
                    elif res.timed_out:
                        self._snapshot.consecutive_metal_faults = 0
                        status = CandidateStatus.ABORTED
                        err = f"Candidate timed out after {item.timeout_s}s (pgid killed)"
                    elif res.returncode != 0:
                        self._snapshot.consecutive_metal_faults = 0
                        status = CandidateStatus.FAILED
                        err = f"Candidate exited with rc={res.returncode}"
                    else:
                        self._snapshot.consecutive_metal_faults = 0
                        status = CandidateStatus.DONE
                        err = None

                    summary = {
                        "returncode": res.returncode,
                        "timed_out": res.timed_out,
                        "metal_fault": metal_fault,
                        "stdout_tail": res.stdout[-1000:],
                        "stderr_tail": res.stderr[-1000:],
                    }
                    self.queue.mark_status(
                        item.candidate_id,
                        status,
                        result=summary,
                        error=err,
                    )
                    processed.append(
                        {
                            "candidate_id": item.candidate_id,
                            "status": status.value,
                            "metal_fault": metal_fault,
                            "timed_out": res.timed_out,
                        }
                    )
                    self._snapshot.active_candidate_id = None
                    self._persist_snapshot()

                    if (
                        self._snapshot.consecutive_metal_faults
                        >= self.config.max_consecutive_metal_faults
                    ):
                        self._snapshot.circuit_breaker_tripped = True
                        circuit_breaker_tripped = True
                        self._persist_snapshot()
                        break
            finally:
                self._snapshot.active_candidate_id = None
                self._restore_8000()

            return {
                "processed": processed,
                "recovered_candidates": recovered_ids,
                "circuit_breaker_tripped": circuit_breaker_tripped,
                "state": self.state.value,
            }
        finally:
            self.lease.release(final_state=self.state.value)

    def status_report(self) -> dict[str, Any]:
        all_items = self.queue.list_all()
        counts: dict[str, int] = {}
        for item in all_items:
            counts[item.status] = counts.get(item.status, 0) + 1
        return {
            "arbiter": self._snapshot.to_dict(),
            "lease": self.lease.read_unmanaged(),
            "queue_counts": counts,
            "queued_ids": [
                item.candidate_id
                for item in all_items
                if item.status == CandidateStatus.QUEUED.value
            ],
        }
