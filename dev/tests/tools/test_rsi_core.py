"""Unit tests for Scheme B RSI core infrastructure (no real :8000 or GPU touched)."""

from __future__ import annotations

import fcntl
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from dev.rsi import cli
from dev.rsi.arbiter import (
    ArbiterConfig,
    ArbiterFSM,
    ArbiterRecoveryError,
    ArbiterState,
    CandidateStatus,
    CommandResult,
    EvalCandidate,
    EvalQueue,
    FlockProbe,
    SubprocessCommandRunner,
    parse_vm_stat_wired_gib,
)
from dev.rsi.ledger import DedupKey, LedgerEntry, LedgerStore
from dev.rsi.profiler import parse_decode_profile, top_k_hotspots
from dev.rsi.sandbox import WorktreeSandbox

REPO_ROOT = Path(__file__).resolve().parents[3]

SAMPLE_DECODE_PROFILE_ATTR = """\
device Apple M5 Ultra, 32768 prompt tokens, 10 cycles per width, fp32 state

== prefill 32768 rows: 3479.74 ms fused, 3573.81 ms as 16371 separate dispatches ==
pipeline                                         count     gpu_ms  share
gguf_prefill_af8g64_a                           1312.0    805.383  22.5%
attention_nvfp4_sparse_kv2_g8_vt                 160.0    671.354  18.8%
moe_expert_gguf_m32_gate_up                      640.0    510.446  14.3%
prefill_gdn_scan_vh32                            480.0    320.139   9.0%

== B1 decode cycle: 12.33 ms fused, 13.84 ms as 808 separate dispatches ==
pipeline                                         count     gpu_ms  share
moe_expert_gguf_m8_gate_up                        40.0      2.471  17.9%
moe_expert_gguf_m8k2_down                         40.0      1.335   9.6%
gguf_matrix_fused_m16                             40.0      1.235   8.9%
"""

SAMPLE_DECODE_PROFILE_CENSUS = """\
== B1 decode cycle: 12.83 ms fused, 13.90 ms as 808 separate dispatches ==
pipeline                                         count     gpu_ms  share
moe_expert_gguf_m8_gate_up                        40.0      2.471  17.9%
gguf_matrix_a_m16                                 79.0      1.086   7.8%

== B1 decode cycle fused census: 3 cycles of 808 dispatches; the cycle 12.83 ms fused, 12.90 ms as a captured cycle (12.75-13.10), 11.95 ms as each pipeline alone ==
routed experts a visit, cycle by cycle (40 visits of 8 rows, 8 a row), distinct and by their routes 1/2-4/5-8/9-16/17+: 28.50 (10.00/12.50/5.00/1.00/0.00) 29.10 (11.00/12.00/5.10/1.00/0.00) 28.00 (9.50/13.00/4.50/1.00/0.00)
pipeline                                      count   fused_us  fused_ms  least_ms   most_ms replayed_us   ratio
moe_expert_gguf_m8_gate_up ~                     40      55.25     2.210     2.150     2.290       61.78    1.12
gguf_matrix_a_m16                                79      12.40     0.980     0.950     1.010       13.75    1.11
"""


class FakeHealthProbe:
    def __init__(self, codes: list[int] | None = None) -> None:
        self.codes = list(codes if codes is not None else [200])
        self.calls: list[str] = []

    def check_health(self, url: str, timeout_s: float = 2.0) -> int:
        self.calls.append(url)
        if len(self.codes) > 1:
            return self.codes.pop(0)
        return self.codes[0]


class FakeLockProbe:
    def __init__(self, busy_paths: set[str] | None = None) -> None:
        self.busy_paths = busy_paths or set()
        self.checked: list[Path] = []

    def is_lock_free(self, path: Path) -> bool:
        self.checked.append(path)
        return str(path) not in self.busy_paths


class FakeArbiterRunner:
    """Deterministic command runner simulating launchctl/pgrep/vm_stat & candidates."""

    def __init__(
        self,
        *,
        loaded: bool = True,
        bootstrap_rcs: list[int] | None = None,
        bootstrap_stderrs: list[str] | None = None,
        pgrep_stdout: str = "",
        wired_pages: int = 470000,  # ~7.17 GiB @ 16KiB pages
        candidate_outcomes: dict[str, CommandResult | Exception] | None = None,
    ) -> None:
        self.loaded = loaded
        self.bootstrap_rcs = list(bootstrap_rcs if bootstrap_rcs is not None else [0])
        self.bootstrap_stderrs = list(bootstrap_stderrs or [])
        self.pgrep_stdout = pgrep_stdout
        self.wired_pages = wired_pages
        self.candidate_outcomes = dict(candidate_outcomes or {})
        self.os_commands: list[list[str]] = []
        self.candidate_runs: list[list[str]] = []

    def run(
        self,
        cmd: Any,
        *,
        cwd: Path | None = None,
        env: Any = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        argv = list(cmd)
        self.os_commands.append(argv)
        if argv[:2] == ["launchctl", "print"]:
            return CommandResult(returncode=0 if self.loaded else 113)
        if argv[:2] == ["launchctl", "bootout"]:
            self.loaded = False
            return CommandResult(returncode=0)
        if argv[:2] == ["launchctl", "bootstrap"]:
            rc = self.bootstrap_rcs.pop(0) if len(self.bootstrap_rcs) > 1 else self.bootstrap_rcs[0]
            err = self.bootstrap_stderrs.pop(0) if self.bootstrap_stderrs else ""
            if rc == 0:
                self.loaded = True
            return CommandResult(returncode=rc, stderr=err)
        if argv[:1] == ["pgrep"]:
            return CommandResult(
                returncode=0 if self.pgrep_stdout.strip() else 1,
                stdout=self.pgrep_stdout,
            )
        if argv[:1] == ["vm_stat"]:
            return CommandResult(
                returncode=0,
                stdout=(
                    "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                    f"Pages wired down: {self.wired_pages}.\n"
                ),
            )
        return CommandResult(returncode=0)

    def run_isolated_candidate(
        self,
        cmd: Any,
        *,
        cwd: Path | None = None,
        env: Any = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        argv = list(cmd)
        self.candidate_runs.append(argv)
        key = argv[0]
        outcome = self.candidate_outcomes.get(key, CommandResult(returncode=0, stdout="ok"))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class LedgerTests(unittest.TestCase):
    def test_seeded_ledger_schema_dedup_and_stats(self) -> None:
        seeded_path = REPO_ROOT / "audit" / "rsi-ledger.jsonl"
        store = LedgerStore(seeded_path)
        entries = store.load()
        self.assertGreaterEqual(len(entries), 17)

        required_keys = {
            "v",
            "ts",
            "cycle_id",
            "hypothesis_id",
            "source",
            "loop_tier",
            "status",
            "dedup",
            "delta_loc",
            "pareto_vec",
            "gates",
            "kill_reason",
            "meta",
        }
        for entry in entries:
            payload = entry.to_dict()
            self.assertEqual(set(payload.keys()), required_keys)
            self.assertEqual(
                set(payload["dedup"].keys()), {"diff_sha", "anchor_sig", "idea_key"}
            )

        ids = {e.hypothesis_id for e in entries}
        for expected_id in (
            "WP-1",
            "WP-2",
            "WP-3A",
            "WP-3B",
            "WP-4A",
            "WP-4B",
            "WP-5",
            "WP-6",
            "v2.8-small-n-wide-matrix-regression",
            "v2.8-block-indexer-256k-32b-unsharding",
            "v2.8-p1-option-a-union-liveness",
            "v2.8-submit-every-6-split-cb",
            "v2.8-moe-64row-prefill",
            "v2.8-turboquant-lossy-kv",
            "v2.9-clue-omlx-qwen4-256k-cold-prefill",
        ):
            self.assertIn(expected_id, ids)

        self.assertTrue(store.is_duplicate(idea_key="omlx-turboquant-4bit-lossy-kv"))
        self.assertTrue(store.is_duplicate(diff_sha="v2.8-wp1"))
        self.assertTrue(
            store.is_duplicate(anchor_sig="sparse_attention_tile.h:461-481")
        )
        self.assertFalse(store.is_duplicate(idea_key="brand-new-idea", diff_sha=""))

        stats = store.summary_stats()
        self.assertEqual(stats["accepted"], 10)
        self.assertEqual(stats["rejected"] + stats["falsified"], 6)
        self.assertEqual(stats["discovery"], 1)
        self.assertIn("radar:omlx", stats["by_source"])
        self.assertIn("council", stats["by_source"])
        self.assertEqual(stats["by_source"]["council"]["hit_rate"], 0.8)

    def test_append_and_query_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "rsi-ledger.jsonl"
            store = LedgerStore(ledger_path)
            self.assertEqual(store.load(), [])
            store.append(
                LedgerEntry(
                    hypothesis_id="exp-1",
                    source="profiler",
                    loop_tier="L1",
                    status="ACCEPTED",
                    cycle_id="c-1",
                    dedup=DedupKey(
                        diff_sha="abc123",
                        anchor_sig="MoE.cpp:10",
                        idea_key="moe-split-tune",
                    ),
                    delta_loc={"runtime_engine": 0},
                    pareto_vec={"b1_pct": 1.8},
                    gates={"abba": "PASS"},
                )
            )
            store.append(
                LedgerEntry(
                    hypothesis_id="exp-2",
                    source="profiler",
                    loop_tier="L1",
                    status="REJECTED",
                    cycle_id="c-1",
                    dedup=DedupKey(idea_key="dead-end-2"),
                    kill_reason="ABBA CI_lo <= +1.0%",
                )
            )
            self.assertEqual(len(store.query(source="profiler")), 2)
            self.assertEqual(len(store.query(status="ACCEPTED")), 1)
            self.assertTrue(
                store.is_duplicate(idea_key="dead-end-2", statuses={"REJECTED"})
            )
            self.assertFalse(
                store.is_duplicate(idea_key="dead-end-2", statuses={"ACCEPTED"})
            )
            stats = store.summary_stats()
            self.assertEqual(stats["by_source"]["profiler"]["hit_rate"], 0.5)


class ProfilerTests(unittest.TestCase):
    def test_parse_attribution_and_top_k(self) -> None:
        report = parse_decode_profile(SAMPLE_DECODE_PROFILE_ATTR)
        self.assertEqual(len(report.attribution_sections), 2)
        self.assertEqual(report.attribution_sections[0].title, "prefill 32768 rows")
        self.assertAlmostEqual(report.attribution_sections[0].fused_ms, 3479.74)
        self.assertAlmostEqual(report.attribution_sections[0].separate_ms, 3573.81)

        top3 = top_k_hotspots(report, k=3)
        self.assertEqual(len(top3), 3)
        self.assertEqual(top3[0]["pipeline"], "gguf_prefill_af8g64_a")
        self.assertAlmostEqual(top3[0]["count"], 1312.0)
        self.assertAlmostEqual(top3[0]["gpu_ms"], 805.383)
        self.assertAlmostEqual(top3[0]["share_pct"], 22.5)
        self.assertAlmostEqual(top3[0]["fused_ms"], 3479.74)
        self.assertAlmostEqual(top3[0]["separate_ms"], 3573.81)

        b1_top = top_k_hotspots(report, k=2, section="B1 decode")
        self.assertEqual(
            [item["pipeline"] for item in b1_top],
            ["moe_expert_gguf_m8_gate_up", "moe_expert_gguf_m8k2_down"],
        )

    def test_parse_census_with_indirect_marker(self) -> None:
        report = parse_decode_profile(SAMPLE_DECODE_PROFILE_CENSUS)
        self.assertEqual(len(report.census_sections), 1)
        census = report.census_sections[0]
        self.assertEqual(census.cycles, 3)
        self.assertEqual(census.dispatches, 808)
        self.assertTrue(census.rows[0].indirect)
        self.assertEqual(census.rows[0].pipeline, "moe_expert_gguf_m8_gate_up")
        self.assertAlmostEqual(census.rows[0].replayed_us or 0.0, 61.78)
        self.assertAlmostEqual(census.rows[0].ratio or 0.0, 1.12)

        top = top_k_hotspots(report, k=2)
        self.assertIn("census", top[0])
        self.assertTrue(top[0]["census"]["indirect"])


class ArbiterTests(unittest.TestCase):
    def _make_arbiter(
        self,
        tmp: Path,
        *,
        runner: FakeArbiterRunner,
        health: FakeHealthProbe | None = None,
        locks: FakeLockProbe | None = None,
    ) -> ArbiterFSM:
        cfg = ArbiterConfig(
            repo_root=tmp,
            state_path=tmp / "audit" / ".rsi-arbiter.json",
            queue_dir=tmp / "audit" / ".rsi-queue",
            lease_path=tmp / "config" / "arbiter.lease",
            launch_agent_plist=tmp / "com.ultra.splash-studio.plist",
            serve_lock_paths=(tmp / "build" / "runtime" / "serve-8000.lock",),
            wired_ram_threshold_gib=16.0,
            drain_wait_timeout_s=1.0,
            drain_poll_interval_s=0.01,
            bootstrap_backoff_s=(0.01, 0.02, 0.04, 0.08, 0.16),
            health_wait_timeout_s=1.0,
            health_poll_interval_s=0.01,
        )
        return ArbiterFSM(
            cfg,
            runner=runner,
            health_probe=health or FakeHealthProbe([200]),
            lock_probe=locks or FakeLockProbe(),
            sleep_fn=lambda _s: None,
            uid_fn=lambda: 501,
        )

    def test_parse_vm_stat_wired_gib(self) -> None:
        sample = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 100.\n"
            "Pages wired down: 477184.\n"
        )
        self.assertAlmostEqual(parse_vm_stat_wired_gib(sample), 7.28)

    def test_real_flock_probe_and_no_os_replace_on_lease(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "serve-8000.lock"
            probe = FlockProbe()
            self.assertTrue(probe.is_lock_free(lock_path))
            with lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertFalse(probe.is_lock_free(lock_path))
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            self.assertTrue(probe.is_lock_free(lock_path))

    def test_happy_drain_and_bootstrap_retry_36_5(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            runner = FakeArbiterRunner(
                loaded=True,
                bootstrap_rcs=[36, 5, 0],
                bootstrap_stderrs=[
                    "Bootstrap failed: 36: Operation now in progress",
                    "Bootstrap failed: 5: Input/output error",
                    "",
                ],
                candidate_outcomes={
                    "cand-a": CommandResult(returncode=0, stdout="ok-a"),
                    "cand-b": CommandResult(returncode=0, stdout="ok-b"),
                },
            )
            sleeps: list[float] = []
            health = FakeHealthProbe([0, 200])
            fsm = self._make_arbiter(tmp, runner=runner, health=health)
            fsm._sleep = sleeps.append

            # Create lease file first to verify its inode is preserved (no os.replace).
            fsm.config.lease_path.parent.mkdir(parents=True, exist_ok=True)
            fsm.config.lease_path.write_text("{}", encoding="utf-8")
            inode_before = fsm.config.lease_path.stat().st_ino

            fsm.queue.enqueue(
                EvalCandidate(
                    candidate_id="c1",
                    hypothesis_id="h1",
                    branch="rsi/exp-1",
                    command=["cand-a"],
                )
            )
            fsm.queue.enqueue(
                EvalCandidate(
                    candidate_id="c2",
                    hypothesis_id="h2",
                    branch="rsi/exp-2",
                    command=["cand-b"],
                )
            )

            summary = fsm.drain()
            self.assertEqual(summary["state"], ArbiterState.THINK_BUILD.value)
            self.assertFalse(summary["circuit_breaker_tripped"])
            self.assertEqual([p["status"] for p in summary["processed"]], ["DONE", "DONE"])
            self.assertEqual(fsm.config.lease_path.stat().st_ino, inode_before)
            self.assertEqual(sleeps[:2], [0.01, 0.02])
            self.assertEqual(runner.bootstrap_rcs, [0])
            self.assertEqual(fsm.state, ArbiterState.THINK_BUILD)

    def test_four_part_solo_readiness_guards_and_finally_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            busy_lock = tmp / "build" / "runtime" / "serve-8000.lock"
            runner = FakeArbiterRunner(
                loaded=False,
                pgrep_stdout="99999 /tmp/serve-native --port 8001\n",
                wired_pages=1_500_000,  # ~22.89 GiB > 16 GiB
            )
            fsm = self._make_arbiter(
                tmp,
                runner=runner,
                locks=FakeLockProbe({str(busy_lock)}),
            )
            status = fsm.check_solo_readiness()
            self.assertFalse(status.ready)
            self.assertTrue(status.launchd_absent)
            self.assertFalse(status.lock_free)
            self.assertFalse(status.zero_rival_engines)
            self.assertFalse(status.wired_ram_ok)

            fsm.queue.enqueue(
                EvalCandidate(
                    candidate_id="c1",
                    hypothesis_id="h1",
                    branch="rsi/exp-1",
                    command=["cand-a"],
                )
            )
            clock = [0.0]

            def adv_monotonic() -> float:
                clock[0] += 0.6
                return clock[0]

            fsm._monotonic = adv_monotonic
            with self.assertRaises(RuntimeError):
                fsm.drain()
            # Even when barrier fails, finally must restore :8000 to THINK_BUILD.
            self.assertEqual(fsm.state, ArbiterState.THINK_BUILD)
            self.assertEqual(runner.candidate_runs, [])

    def test_single_metal_fault_resets_after_healthy_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            runner = FakeArbiterRunner(
                loaded=True,
                candidate_outcomes={
                    "fault-1": CommandResult(returncode=1, metal_fault=True),
                    "ok-1": CommandResult(returncode=0),
                    "fault-2": CommandResult(returncode=-6, stderr="SIGABRT"),
                },
            )
            fsm = self._make_arbiter(tmp, runner=runner)
            for idx, cmd in enumerate(("fault-1", "ok-1", "fault-2"), start=1):
                fsm.queue.enqueue(
                    EvalCandidate(
                        candidate_id=f"c{idx}",
                        hypothesis_id=f"h{idx}",
                        branch=f"rsi/exp-{idx}",
                        command=[cmd],
                    )
                )
            res = fsm.drain()
            self.assertFalse(res["circuit_breaker_tripped"])
            self.assertEqual(len(res["processed"]), 3)
            self.assertEqual(fsm.snapshot.consecutive_metal_faults, 1)

    def test_two_consecutive_metal_faults_trips_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            runner = FakeArbiterRunner(
                loaded=True,
                candidate_outcomes={
                    "ok-1": CommandResult(returncode=0),
                    "fault-1": CommandResult(returncode=-11, stderr="SIGSEGV Metal fault"),
                    "fault-2": CommandResult(
                        returncode=1,
                        stderr="Execution of the command buffer was aborted",
                    ),
                    "never-run": CommandResult(returncode=0),
                },
            )
            fsm = self._make_arbiter(tmp, runner=runner)
            for idx, cmd in enumerate(("ok-1", "fault-1", "fault-2", "never-run"), start=1):
                fsm.queue.enqueue(
                    EvalCandidate(
                        candidate_id=f"c{idx}",
                        hypothesis_id=f"h{idx}",
                        branch=f"rsi/exp-{idx}",
                        command=[cmd],
                    )
                )

            res = fsm.drain()
            self.assertTrue(res["circuit_breaker_tripped"])
            self.assertEqual(len(res["processed"]), 3)
            self.assertEqual(runner.candidate_runs, [["ok-1"], ["fault-1"], ["fault-2"]])
            self.assertEqual(fsm.queue.get("c4").status, CandidateStatus.QUEUED.value)
            self.assertEqual(fsm.state, ArbiterState.THINK_BUILD)
            self.assertTrue(fsm.snapshot.circuit_breaker_tripped)

    def test_crash_recovery_running_to_queued_and_restore_8000(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            runner = FakeArbiterRunner(loaded=False)
            health = FakeHealthProbe([0, 200])
            fsm = self._make_arbiter(tmp, runner=runner, health=health)

            fsm.queue.enqueue(
                EvalCandidate(
                    candidate_id="c-crash",
                    hypothesis_id="h-crash",
                    branch="rsi/exp-crash",
                    command=["cand"],
                )
            )
            fsm.queue.mark_status("c-crash", CandidateStatus.RUNNING, increment_attempt=True)
            fsm._transition(ArbiterState.EXCLUSIVE_MEASURE)
            fsm.config.lease_path.parent.mkdir(parents=True, exist_ok=True)
            fsm.config.lease_path.write_text(
                json.dumps({"active": True, "pid": 999999, "state": "EXCLUSIVE_MEASURE"}),
                encoding="utf-8",
            )

            report = fsm.recover()
            self.assertEqual(report["recovered_candidates"], ["c-crash"])
            self.assertTrue(report["dirty_lease_detected"])
            self.assertTrue(report["restored_8000"])
            self.assertEqual(fsm.queue.get("c-crash").status, CandidateStatus.QUEUED.value)
            self.assertEqual(fsm.state, ArbiterState.THINK_BUILD)
            self.assertFalse(fsm.lease.read_unmanaged()["active"])

    def test_finally_restores_8000_even_on_unexpected_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            runner = FakeArbiterRunner(
                loaded=True,
                candidate_outcomes={"boom": OSError("unexpected spawn error")},
            )
            fsm = self._make_arbiter(tmp, runner=runner)
            fsm.queue.enqueue(
                EvalCandidate(
                    candidate_id="c-boom",
                    hypothesis_id="h-boom",
                    branch="rsi/exp-boom",
                    command=["boom"],
                )
            )
            with self.assertRaises(OSError):
                fsm.drain()
            self.assertEqual(fsm.state, ArbiterState.THINK_BUILD)
            self.assertTrue(runner.loaded)

    def test_recovery_timeout_raises_and_stays_in_recover_8000(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            runner = FakeArbiterRunner(loaded=False, bootstrap_rcs=[36])
            health = FakeHealthProbe([0])
            fsm = self._make_arbiter(tmp, runner=runner, health=health)
            clock = [0.0]

            def adv_monotonic() -> float:
                clock[0] += 0.6
                return clock[0]

            fsm._monotonic = adv_monotonic
            with self.assertRaises(ArbiterRecoveryError):
                fsm.recover()
            self.assertEqual(fsm.state, ArbiterState.RECOVER_8000)

    def test_real_killpg_timeout_isolation(self) -> None:
        signals_sent: list[tuple[int, int]] = []

        def tracked_killpg(pgid: int, sig: int) -> None:
            signals_sent.append((pgid, sig))
            os.killpg(pgid, sig)

        runner = SubprocessCommandRunner(killpg_fn=tracked_killpg, grace_s=0.1)
        res = runner.run_isolated_candidate(
            ["python3", "-c", "import time; time.sleep(30)"],
            timeout_s=0.15,
        )
        self.assertTrue(res.timed_out)
        self.assertTrue(
            any(sig == signal.SIGTERM for _, sig in signals_sent),
            f"expected SIGTERM via killpg, got {signals_sent}",
        )

    def test_eval_queue_standalone_and_c04_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            q = EvalQueue(Path(tmp_dir) / "q")
            q.enqueue(
                EvalCandidate(
                    candidate_id="q1",
                    hypothesis_id="h1",
                    branch="rsi/exp-q1",
                    command=["echo", "1"],
                )
            )
            with self.assertRaises(FileExistsError):
                q.enqueue(
                    EvalCandidate(
                        candidate_id="q1",
                        hypothesis_id="h1",
                        branch="rsi/exp-q1",
                        command=["echo", "1"],
                    )
                )
            with self.assertRaises(ValueError):
                q.enqueue(
                    EvalCandidate(
                        candidate_id="bad",
                        hypothesis_id="h",
                        branch="main",
                        command=["echo", "1"],
                    )
                )
            self.assertEqual([c.candidate_id for c in q.list_queued()], ["q1"])


class SandboxTests(unittest.TestCase):
    def test_sandbox_command_construction_and_cow_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve()
            (root / "build" / "engine").mkdir(parents=True)
            (root / "build" / "splash").write_text("bin")
            (root / "build" / "engine" / "BuildIdentity.hpp").write_text("// id")
            (root / "build" / "engine" / "main.o").write_text("obj")
            (root / "build" / "engine" / "keep.o").write_text("keep")

            recorded_cmds: list[list[str]] = []

            def fake_runner(
                cmd: Any, *, cwd: Path | None = None, check: bool = True
            ) -> subprocess.CompletedProcess[str]:
                argv = list(cmd)
                recorded_cmds.append(argv)
                if argv[:3] == ["cp", "-c", "-R"]:
                    return subprocess.CompletedProcess(argv, 1, "", "Operation not supported")
                if argv[:2] == ["cp", "-R"]:
                    src, dst = Path(argv[2]), Path(argv[3])
                    import shutil

                    shutil.copytree(src, dst)
                    return subprocess.CompletedProcess(argv, 0, "", "")
                return subprocess.CompletedProcess(argv, 0, "", "")

            sb = WorktreeSandbox(
                root,
                "42",
                worktree_base=root / "wt",
                runner=fake_runner,
            )
            handle = sb.provision()
            self.assertFalse(handle.cloned_with_cow)
            self.assertEqual(handle.branch, "rsi/exp-42")
            self.assertFalse((handle.worktree_path / "build" / "splash").exists())
            self.assertFalse(
                (handle.worktree_path / "build" / "engine" / "BuildIdentity.hpp").exists()
            )
            self.assertFalse((handle.worktree_path / "build" / "engine" / "main.o").exists())
            self.assertTrue((handle.worktree_path / "build" / "engine" / "keep.o").exists())
            self.assertFalse((handle.worktree_path / ".venv").exists())

            make_cmd = sb.make_command(["all"], jobs=8)
            self.assertEqual(
                make_cmd,
                ["make", "-j8", f"VENV={(root / '.venv').resolve()}", "all"],
            )

            # Reject symlinked .venv per Makefile:153-155
            (handle.worktree_path / ".venv").symlink_to(root / ".venv")
            with self.assertRaises(RuntimeError):
                sb.make_command(["all"])
            (handle.worktree_path / ".venv").unlink()

            sb.cleanup()
            self.assertIn(
                ["git", "worktree", "add", "-b", "rsi/exp-42", str(sb.worktree_path), "HEAD"],
                recorded_cmds,
            )
            self.assertIn(["cp", "-c", "-R", str(root / "build"), str(sb.worktree_path / "build")], recorded_cmds)
            self.assertIn(["cp", "-R", str(root / "build"), str(sb.worktree_path / "build")], recorded_cmds)
            self.assertIn(
                ["git", "worktree", "remove", "--force", str(sb.worktree_path)],
                recorded_cmds,
            )
            self.assertIn(["git", "branch", "-D", "rsi/exp-42"], recorded_cmds)

    def test_sandbox_real_git_worktree_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = Path(tmp_dir) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            (repo / "README.md").write_text("hello\n")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            (repo / "build" / "engine").mkdir(parents=True)
            (repo / "build" / "splash").write_text("bin")
            (repo / "build" / "engine" / "BuildIdentity.hpp").write_text("// id")
            (repo / "build" / "engine" / "main.o").write_text("obj")
            (repo / "build" / "splash.metallib").write_text("lib")

            with WorktreeSandbox(repo, "smoke-1", worktree_base=Path(tmp_dir) / "wts") as handle:
                self.assertTrue((handle.worktree_path / "README.md").is_file())
                self.assertTrue((handle.worktree_path / "build" / "splash.metallib").is_file())
                self.assertFalse((handle.worktree_path / "build" / "splash").exists())
                self.assertFalse((handle.worktree_path / "build" / "engine" / "main.o").exists())
                self.assertFalse(
                    (handle.worktree_path / "build" / "engine" / "BuildIdentity.hpp").exists()
                )

            branches = subprocess.run(
                ["git", "branch", "--list", "rsi/exp-smoke-1"],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            self.assertEqual(branches, "")


class CliTests(unittest.TestCase):
    def test_cli_subcommands_and_c04_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            ledger_path = tmp / "ledger.jsonl"
            LedgerStore(ledger_path).append(
                LedgerEntry(
                    hypothesis_id="h-cli",
                    source="profiler",
                    loop_tier="L1",
                    status="ACCEPTED",
                    dedup=DedupKey(idea_key="cli-test"),
                )
            )
            state_path = tmp / "arbiter.json"
            queue_dir = tmp / "queue"
            lease_path = tmp / "arbiter.lease"
            prof_file = tmp / "prof.txt"
            prof_file.write_text(SAMPLE_DECODE_PROFILE_ATTR, encoding="utf-8")

            base = [
                "--repo-root",
                str(tmp),
                "--ledger-path",
                str(ledger_path),
                "--state-path",
                str(state_path),
                "--queue-dir",
                str(queue_dir),
                "--lease-path",
                str(lease_path),
            ]

            for argv in (
                [*base, "status"],
                [*base, "ledger", "--stats"],
                [*base, "ledger", "--check-dup", "--idea-key", "cli-test"],
                [*base, "profile-parse", "--file", str(prof_file), "--top-k", "3"],
                [
                    *base,
                    "enqueue",
                    "--candidate-id",
                    "cand-1",
                    "--hypothesis-id",
                    "h-cli",
                    "--branch",
                    "rsi/exp-cli",
                    "--cmd",
                    "echo",
                    "ok",
                ],
                [*base, "drain", "--dry-run"],
                [*base, "recover", "--dry-run"],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0, msg=f"argv={argv}")
                json.loads(buf.getvalue())

            # C-04 rejections
            for bad_args in (
                [
                    *base,
                    "enqueue",
                    "--candidate-id",
                    "bad1",
                    "--hypothesis-id",
                    "h",
                    "--branch",
                    "main",
                    "--cmd",
                    "echo",
                    "hi",
                ],
                [
                    *base,
                    "enqueue",
                    "--candidate-id",
                    "bad2",
                    "--hypothesis-id",
                    "h",
                    "--branch",
                    "rsi/exp-x",
                    "--cmd",
                    "git",
                    "push",
                    "origin",
                    "main",
                ],
                [
                    *base,
                    "enqueue",
                    "--candidate-id",
                    "bad3",
                    "--hypothesis-id",
                    "h",
                    "--branch",
                    "rsi/exp-x",
                    "--cmd",
                    "wrangler",
                    "pages",
                    "deploy",
                ],
            ):
                rc = cli.main(bad_args)
                self.assertEqual(rc, 2)

            proc = subprocess.run(
                [sys.executable, "-m", "dev.rsi.cli", *base, "ledger", "--stats"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["total"], 1)

    def test_lease_contention_refuses_second_arbiter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            lease_path = tmp / "arbiter.lease"
            lease_path.write_text("{}", encoding="utf-8")
            cfg = ArbiterConfig(
                repo_root=tmp,
                state_path=tmp / "state.json",
                queue_dir=tmp / "queue",
                lease_path=lease_path,
            )
            fsm = ArbiterFSM(
                cfg,
                runner=FakeArbiterRunner(loaded=True),
                health_probe=FakeHealthProbe([200]),
                lock_probe=FakeLockProbe(),
            )
            with lease_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with self.assertRaises(RuntimeError):
                        fsm.drain()
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    unittest.main()
