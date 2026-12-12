"""Tests for FitnessOracle (DR-003) and check_architecture C-03 anti-entropy guards."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dev.benchmarks import abba
from dev.rsi.oracle import (
    DEFAULT_HOLDOUT_DIR,
    INCONCLUSIVE,
    PROMOTE,
    REJECT,
    FitnessOracle,
    Tier0Result,
    Tier1Result,
    Verdict,
)
from dev.tools import check_architecture

SEQUENCES = [[3, 1, 2, 3, 0], [1, 2, 3, 0]]


def _write_logits_dump(directory: Path, records, rows) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sequences.txt").write_text(
        "".join(" ".join(map(str, seq)) + "\n" for seq in SEQUENCES)
    )
    (directory / "records.txt").write_text(
        "".join(f"{seq} {prefix}\n" for seq, prefix in records)
    )
    np.asarray(rows, dtype="<f4").tofile(directory / "logits.f32")
    return directory


class RsiOracleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.oracle = FitnessOracle()
        self.pass_t0 = Tier0Result(
            passed=True,
            engine_loc=35_614,
            engine_budget=35_630,
            domain_locs={"runtime/ops": 17_473},
            domain_budgets={"runtime/ops": 17_973},
            returncode=0,
            reasons=["tier0 passed"],
        )
        self.pass_t1 = Tier1Result(
            passed=True,
            track="bit_exact",
            digest_match=True,
            fp64_32lane_ok=True,
            reasons=["bit_exact digest match"],
        )

    def test_eval_tier0_runs_and_parses_real_repo_architecture(self) -> None:
        res = self.oracle.eval_tier0()
        self.assertTrue(res.passed, res.reasons)
        self.assertEqual(res.returncode, 0)
        self.assertIsNotNone(res.engine_loc)
        self.assertLessEqual(res.engine_loc, res.engine_budget)
        for domain in ("runtime/ops", "runtime/model", "runtime/metal", "server"):
            self.assertIn(domain, res.domain_locs)
            self.assertLessEqual(res.domain_locs[domain], res.domain_budgets[domain])

    def test_noisy_and_same_distribution_abba_samples_are_inconclusive(self) -> None:
        # Case A: high round-to-round noise (> 5% ABBA limit) -> INCONCLUSIVE.
        noisy = self.oracle.eval_tier2(
            baseline_ms=[[95.0, 96.0], [105.0, 104.0]],
            candidate_ms=[[92.0, 93.0], [92.5, 93.5]],
        )
        self.assertEqual(noisy.verdict, INCONCLUSIVE)
        self.assertFalse(noisy.passed)
        self.assertGreater(noisy.abba_noise, 0.05)

        # Case B: same-distribution samples (high within-round variance, small apparent mean shift).
        same_dist = self.oracle.eval_tier2(
            baseline_ms=[[96.0, 104.0], [97.0, 103.0]],
            candidate_ms=[[94.5, 102.5], [95.5, 101.5]],
        )
        self.assertEqual(same_dist.verdict, INCONCLUSIVE)
        self.assertLessEqual(same_dist.ci_low_pct, 1.0)

        verdict = self.oracle.decide(
            tier0=self.pass_t0, tier1=self.pass_t1, tier2=same_dist
        )
        self.assertIsInstance(verdict, Verdict)
        self.assertEqual(verdict.decision, INCONCLUSIVE)
        parsed = json.loads(verdict.to_json())
        self.assertEqual(parsed["decision"], INCONCLUSIVE)

    def test_abba_passing_1_9_pct_slowdown_is_rejected_by_oracle(self) -> None:
        # Raw abba.py allows up to +2% regression (101.9 vs 100.0 -> PASS).
        raw = abba.compare_samples([[100.0], [101.9], [101.9], [100.0]])
        self.assertTrue(raw["pass"])

        t2 = self.oracle.eval_tier2(
            baseline_ms=[[100.0], [100.0]],
            candidate_ms=[[101.9], [101.9]],
        )
        self.assertEqual(t2.verdict, REJECT)
        self.assertFalse(t2.passed)
        self.assertLess(t2.speedup_pct, 0.0)

        verdict = self.oracle.decide(tier0=self.pass_t0, tier1=self.pass_t1, tier2=t2)
        self.assertEqual(verdict.decision, REJECT)

    def test_genuine_2_5_pct_low_noise_speedup_promotes(self) -> None:
        t2 = self.oracle.eval_tier2(
            baseline_ms=[[100.0, 100.1, 99.9], [100.0, 99.95, 100.05]],
            candidate_ms=[[97.5, 97.45, 97.55], [97.5, 97.52, 97.48]],
        )
        self.assertEqual(t2.verdict, PROMOTE)
        self.assertTrue(t2.passed)
        self.assertGreater(t2.ci_low_pct, 1.0)
        self.assertLessEqual(t2.abba_noise, 0.05)

        verdict = self.oracle.decide(tier0=self.pass_t0, tier1=self.pass_t1, tier2=t2)
        self.assertEqual(verdict.decision, PROMOTE)
        parsed = json.loads(verdict.to_json())
        self.assertEqual(parsed["decision"], PROMOTE)
        self.assertTrue(parsed["reasons"])

    def test_tok_per_s_conversion_to_ms_per_tok(self) -> None:
        # 102.5 tok/s vs 100.0 tok/s -> exact +2.5% speedup after conversion to ms/tok.
        t2 = self.oracle.eval_tier2(
            baseline_ms=[[100.0, 100.1], [99.9, 100.0]],
            candidate_ms=[[102.5, 102.6], [102.4, 102.5]],
            unit="tok/s",
        )
        self.assertAlmostEqual(t2.baseline_ms, 10.0, places=3)
        self.assertAlmostEqual(t2.speedup_pct, 2.5, places=1)
        self.assertEqual(t2.verdict, PROMOTE)

    def test_single_metric_0_8_pct_regression_rejects_despite_overall_gain(self) -> None:
        t2 = self.oracle.eval_tier2(
            baseline_ms=[[100.0, 100.0], [100.0, 100.0]],
            candidate_ms=[[97.0, 97.0], [97.0, 97.0]],
            per_metric_baseline={
                "prefill_256k_ms": 1000.0,
                "decode_256k_ms": 100.0,
            },
            per_metric_candidate={
                "prefill_256k_ms": 950.0,
                "decode_256k_ms": 100.8,  # ~ -0.79% regression (< -0.5%)
            },
        )
        self.assertEqual(t2.verdict, REJECT)
        self.assertFalse(t2.passed)
        self.assertIsNotNone(t2.worst_regression_pct)
        self.assertLess(t2.worst_regression_pct, -0.5)
        self.assertTrue(any("decode_256k_ms" in r for r in t2.reasons))

    def test_tier1_bit_exact_and_kl_bounded_gates(self) -> None:
        # Bit-exact pass and mismatch.
        exact_ok = self.oracle.eval_tier1(
            "bit_exact", baseline_digest="abc123", candidate_digest="abc123"
        )
        self.assertTrue(exact_ok.passed)

        exact_bad = self.oracle.eval_tier1(
            "bit_exact", baseline_digest="abc123", candidate_digest="abc124"
        )
        self.assertFalse(exact_bad.passed)
        t2_good = self.oracle.eval_tier2(
            baseline_ms=[100.0, 100.0], candidate_ms=[97.0, 97.0]
        )
        self.assertEqual(
            self.oracle.decide(
                tier0=self.pass_t0, tier1=exact_bad, tier2=t2_good
            ).decision,
            REJECT,
        )

        # kl_bounded via real logit_compare.compare().
        records = [(0, 1), (0, 3), (1, 2)]
        ref_rows = [
            [4.0, 0.0, 1.0, -1.0],
            [0.5, 4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ]
        near_rows = [
            [4.0005, 0.0, 1.0, -1.0],
            [0.5, 4.0005, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0005],
        ]
        bad_kl_rows = [
            [4.0, 0.0, 1.0, -1.0],
            [0.5, 4.2, 0.2, 0.0],  # same top-1, larger KL
            [0.0, 0.0, 0.0, 5.0],
        ]
        bad_top1_rows = [
            [0.0, 4.0, 1.0, -1.0],  # top-1 flipped
            [0.5, 4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir = _write_logits_dump(root / "ref", records, ref_rows)
            near_dir = _write_logits_dump(root / "near", records, near_rows)
            bad_kl_dir = _write_logits_dump(root / "bad_kl", records, bad_kl_rows)
            bad_top1_dir = _write_logits_dump(root / "bad_top1", records, bad_top1_rows)

            kl_pass = self.oracle.eval_tier1(
                "kl_bounded",
                reference_logits=ref_dir,
                candidate_logits=near_dir,
                fp64_32lane_ok=True,
            )
            self.assertTrue(kl_pass.passed, kl_pass.reasons)
            self.assertGreaterEqual(kl_pass.top1_agreement, 0.999)
            self.assertLessEqual(kl_pass.kl_mean, 1e-5)
            self.assertLessEqual(kl_pass.kl_p99, 1e-4)

            kl_fail_fp64 = self.oracle.eval_tier1(
                "kl_bounded",
                reference_logits=ref_dir,
                candidate_logits=near_dir,
                fp64_32lane_ok=False,
            )
            self.assertFalse(kl_fail_fp64.passed)

            kl_fail_div = self.oracle.eval_tier1(
                "kl_bounded",
                reference_logits=ref_dir,
                candidate_logits=bad_kl_dir,
            )
            self.assertFalse(kl_fail_div.passed)

            kl_fail_top1 = self.oracle.eval_tier1(
                "kl_bounded",
                reference_logits=ref_dir,
                candidate_logits=bad_top1_dir,
            )
            self.assertFalse(kl_fail_top1.passed)

    def test_out_of_repo_holdout_loader_and_evaluator(self) -> None:
        suite = self.oracle.load_holdout(DEFAULT_HOLDOUT_DIR)
        self.assertEqual(
            set(suite.categories),
            {"non_shared_long_context", "agent_tool_use", "non_greedy_sampling"},
        )
        self.assertGreaterEqual(suite.total_cases, 12)

        # Holdout inside git repo must be refused.
        repo_root = Path(__file__).resolve().parents[3]
        with self.assertRaises(ValueError):
            self.oracle.load_holdout(repo_root / "dev/rsi", repo_root=repo_root)

        # Evaluate holdout passing and regression cases.
        h_pass = self.oracle.eval_holdout(
            baseline_scores={
                "non_shared_long_context": 100.0,
                "agent_tool_use": 50.0,
                "non_greedy_sampling": 20.0,
            },
            candidate_scores={
                "non_shared_long_context": 97.0,
                "agent_tool_use": 49.0,
                "non_greedy_sampling": 19.6,
            },
        )
        self.assertTrue(h_pass.passed)
        self.assertEqual(h_pass.verdict, PROMOTE)

        h_fail = self.oracle.eval_holdout(
            baseline_scores={
                "non_shared_long_context": 100.0,
                "agent_tool_use": 50.0,
                "non_greedy_sampling": 20.0,
            },
            candidate_scores={
                "non_shared_long_context": 96.0,
                "agent_tool_use": 50.5,  # -0.99% regression
                "non_greedy_sampling": 19.5,
            },
        )
        self.assertFalse(h_fail.passed)
        self.assertEqual(h_fail.verdict, REJECT)

    def test_c06_competitor_gate_in_decide(self) -> None:
        t2 = self.oracle.eval_tier2(
            baseline_ms=[100.0, 100.0], candidate_ms=[97.0, 97.0]
        )
        c06_lose = self.oracle.eval_competitor(
            9000.0, {"omlx": 9059.0, "strata": 8500.0}
        )
        self.assertFalse(c06_lose.passed)
        self.assertEqual(
            self.oracle.decide(
                tier0=self.pass_t0,
                tier1=self.pass_t1,
                tier2=t2,
                competitor=c06_lose,
            ).decision,
            REJECT,
        )

        c06_win = self.oracle.eval_competitor(
            9200.0, {"omlx": 9059.0, "strata": 8500.0}
        )
        self.assertTrue(c06_win.passed)
        self.assertEqual(
            self.oracle.decide(
                tier0=self.pass_t0,
                tier1=self.pass_t1,
                tier2=t2,
                competitor=c06_win,
            ).decision,
            PROMOTE,
        )

    def test_check_architecture_domain_budgets_and_env_switch_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runtime/ops").mkdir(parents=True)
            (root / "runtime/ops/Attention.cpp").write_text(
                'const char *v = std::getenv("SPLASH_SPARSE_G12_BLOCKS");\n'
            )
            (root / "server").mkdir(parents=True)
            (root / "server/runtime.py").write_text(
                'import os\nflag = os.environ.get("SPLASH_CRASH_TRACE")\n'
            )
            with mock.patch.object(check_architecture, "ROOT", root):
                self.assertEqual(check_architecture.check_env_switches(), [])
                self.assertEqual(check_architecture.domain_lines()["runtime/ops"], 1)
                self.assertEqual(check_architecture.domain_lines()["server"], 2)

                # Adding an unregistered env switch in runtime or server triggers error.
                (root / "runtime/ops/Bad.cpp").write_text(
                    'const char *x = std::getenv("SPLASH_HIDDEN_KNOB");\n'
                )
                (root / "server/bad.py").write_text(
                    'import os\ny = os.environ.get("SPLASH_SNEAKY")\n'
                )
                errs = check_architecture.check_env_switches()
                self.assertEqual(
                    errs,
                    [
                        "runtime/ops/Bad.cpp: reads unregistered environment switch (SPLASH_HIDDEN_KNOB)",
                        "server/bad.py: reads unregistered environment switch (SPLASH_SNEAKY)",
                    ],
                )
                # Stale allowlist check catches unused registered switches.
                self.assertEqual(
                    check_architecture.stale_env_switches(),
                    ["HOME", "SPLASH_APP_PID", "SPLASH_ENGINE_STOPPED_BY_PARENT"],
                )

            with mock.patch.object(
                check_architecture,
                "DOMAIN_LINE_BUDGETS",
                {"runtime/ops": 1, "server": 1},
            ):
                self.assertEqual(
                    check_architecture.check_domain_sizes(
                        {"runtime/ops": 2, "server": 1}
                    ),
                    ["runtime/ops holds 2 production lines, over its budget 1"],
                )


if __name__ == "__main__":
    unittest.main()
