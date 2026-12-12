"""Four-tier anti-noise and anti-Goodhart FitnessOracle for Splash RSI (DR-003).

Combines:
- Tier-0: Repository architecture & anti-entropy LOC/env gates via
  dev/tools/check_architecture.py.
- Tier-1: Dual-track numerical integrity gate (100% bit-exact digests or
  logit_compare KL bounds + FP64 32-lane invariant).
- Tier-2: ABBA noise gate (<= 5%) + deterministic Bootstrap 95% CI net speedup
  gate (lower bound > +1.0%) + zero individual 256K metric regression worse than
  -0.5%.
- Holdout: Out-of-repo multi-distribution blind prompts loader & evaluator.
- Competitor (C-06): Optional same-weight supremacy check on M5U 256GB / 256K.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dev.benchmarks import abba, logit_compare

PROMOTE = "PROMOTE"
REJECT = "REJECT"
INCONCLUSIVE = "INCONCLUSIVE"

DEFAULT_HOLDOUT_DIR = Path("~/.config/splash-rsi/holdout")
DEFAULT_HOLDOUT_FILE = "blind_prompts.json"

DEFAULT_MIN_TOP1 = 0.999
DEFAULT_MAX_KL_MEAN = 1e-5
DEFAULT_MAX_KL_P99 = 1e-4
DEFAULT_MAX_ABBA_NOISE = abba.NOISE_LIMIT  # 0.05
DEFAULT_MIN_CI_SPEEDUP_PCT = 1.0
DEFAULT_MAX_METRIC_REGRESSION_PCT = 0.5
DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_BOOTSTRAP_N = 2000

REQUIRED_HOLDOUT_CATEGORIES: tuple[str, ...] = (
    "non_shared_long_context",
    "agent_tool_use",
    "non_greedy_sampling",
)

_LOC_LINE_RE = __import__("re").compile(
    r"^(?P<domain>[^:\s]+):\s+(?P<loc>\d+)\s+production lines,\s+budget\s+(?P<budget>\d+)$"
)


def _is_positive_finite(value: Any) -> bool:
    return abba.positive(value)


def _to_ms(value: float, unit: str) -> float:
    if not _is_positive_finite(value):
        raise ValueError(f"sample must be a positive finite number, got {value!r}")
    normalized = unit.strip().lower()
    if normalized in ("ms", "ms/tok", "ms/step"):
        return float(value)
    if normalized in ("tok/s", "tokens/s", "tok_s"):
        return 1000.0 / float(value)
    raise ValueError(f"unsupported metric unit: {unit!r}")


def _convert_series(values: Sequence[float], unit: str) -> list[float]:
    if not values:
        raise ValueError("sample series must not be empty")
    return [_to_ms(v, unit) for v in values]


def _normalize_abba_side(
    samples: Sequence[float] | Sequence[Sequence[float]], unit: str
) -> tuple[list[float], list[float], list[float]]:
    """Normalize either a flat 1D sample series or a 2-round nested sequence
    into (round_a, round_b, flattened_samples) in ms."""
    items = list(samples)
    if not items:
        raise ValueError("samples must not be empty")
    if isinstance(items[0], (list, tuple)):
        if len(items) != 2:
            raise ValueError(
                "nested ABBA side samples must contain exactly 2 rounds (e.g. [R1, R4])"
            )
        round_a = _convert_series(items[0], unit)
        round_b = _convert_series(items[1], unit)
        return round_a, round_b, round_a + round_b
    flat = _convert_series(items, unit)  # type: ignore[arg-type]
    if len(flat) == 1:
        return list(flat), list(flat), flat
    mid = len(flat) // 2
    return flat[:mid], flat[mid:], flat


def _speedup_pct(baseline_ms: float, candidate_ms: float) -> float:
    """Relative speedup percentage (positive means candidate is faster)."""
    return (baseline_ms / candidate_ms - 1.0) * 100.0


def _bootstrap_speedup_ci(
    baseline_samples: Sequence[float],
    candidate_samples: Sequence[float],
    *,
    seed: int,
    n_boot: int,
) -> tuple[float, float]:
    """Deterministic percentile 95% CI of speedup_pct via bootstrap resampling."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    b_arr = np.asarray(baseline_samples, dtype=np.float64)
    c_arr = np.asarray(candidate_samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, len(b_arr), size=(n_boot, len(b_arr)))
    c_idx = rng.integers(0, len(c_arr), size=(n_boot, len(c_arr)))
    b_means = b_arr[b_idx].mean(axis=1)
    c_means = c_arr[c_idx].mean(axis=1)
    boot_speedups = (b_means / c_means - 1.0) * 100.0
    ci_low, ci_high = np.percentile(boot_speedups, [2.5, 97.5])
    return float(ci_low), float(ci_high)


@dataclass(frozen=True)
class Tier0Result:
    passed: bool
    engine_loc: int | None
    engine_budget: int | None
    domain_locs: dict[str, int]
    domain_budgets: dict[str, int]
    returncode: int
    errors: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Tier1Result:
    passed: bool
    track: str
    digest_match: bool | None = None
    top1_agreement: float | None = None
    kl_mean: float | None = None
    kl_p99: float | None = None
    kl_max: float | None = None
    records: int | None = None
    fp64_32lane_ok: bool | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Tier2Result:
    verdict: str
    passed: bool
    baseline_ms: float
    candidate_ms: float
    speedup_pct: float
    ci_low_pct: float
    ci_high_pct: float
    abba_noise: float
    abba_regression: float
    abba_verdict: str
    metric_deltas_pct: dict[str, float] = field(default_factory=dict)
    worst_regression_pct: float | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HoldoutSuite:
    version: int
    source_path: str
    sha256: str
    categories: list[str]
    total_cases: int
    distributions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HoldoutResult:
    verdict: str
    passed: bool
    categories_checked: list[str]
    total_cases: int
    per_distribution: dict[str, dict[str, Any]] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CompetitorResult:
    passed: bool
    track: str
    splash_score: float
    competitors: dict[str, float]
    margin_pct: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Verdict:
    decision: str
    reasons: list[str]
    tier0: dict[str, Any] | None = None
    tier1: dict[str, Any] | None = None
    tier2: dict[str, Any] | None = None
    holdout: dict[str, Any] | None = None
    competitor: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"


class FitnessOracle:
    """Four-tier mechanical verdict oracle enforcing C-02, C-03, and optional C-06."""

    def __init__(
        self,
        *,
        min_top1: float = DEFAULT_MIN_TOP1,
        max_kl_mean: float = DEFAULT_MAX_KL_MEAN,
        max_kl_p99: float = DEFAULT_MAX_KL_P99,
        max_abba_noise: float = DEFAULT_MAX_ABBA_NOISE,
        min_ci_speedup_pct: float = DEFAULT_MIN_CI_SPEEDUP_PCT,
        max_metric_regression_pct: float = DEFAULT_MAX_METRIC_REGRESSION_PCT,
        bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
        bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    ) -> None:
        self.min_top1 = min_top1
        self.max_kl_mean = max_kl_mean
        self.max_kl_p99 = max_kl_p99
        self.max_abba_noise = max_abba_noise
        self.min_ci_speedup_pct = min_ci_speedup_pct
        self.max_metric_regression_pct = max_metric_regression_pct
        self.bootstrap_seed = bootstrap_seed
        self.bootstrap_n = bootstrap_n

    def eval_tier0(
        self,
        repo_root: Path | str | None = None,
        *,
        python_executable: Path | str | None = None,
    ) -> Tier0Result:
        """Run dev/tools/check_architecture.py and parse engine/domain LOCs."""
        root = (
            Path(repo_root).resolve()
            if repo_root is not None
            else Path(__file__).resolve().parents[2]
        )
        script = root / "dev/tools/check_architecture.py"
        if not script.is_file():
            return Tier0Result(
                passed=False,
                engine_loc=None,
                engine_budget=None,
                domain_locs={},
                domain_budgets={},
                returncode=-1,
                errors=[f"missing architecture script: {script}"],
                reasons=[f"tier0 check script missing: {script}"],
            )
        proc = subprocess.run(
            [str(python_executable or sys.executable), str(script)],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        engine_loc: int | None = None
        engine_budget: int | None = None
        domain_locs: dict[str, int] = {}
        domain_budgets: dict[str, int] = {}

        for line in proc.stdout.splitlines():
            match = _LOC_LINE_RE.match(line.strip())
            if not match:
                continue
            domain = match.group("domain")
            loc = int(match.group("loc"))
            budget = int(match.group("budget"))
            if domain == "runtime/engine":
                engine_loc = loc
                engine_budget = budget
            else:
                domain_locs[domain] = loc
                domain_budgets[domain] = budget

        errors = [
            line.removeprefix("architecture error: ").strip()
            for line in proc.stderr.splitlines()
            if line.strip()
        ]
        reasons: list[str] = []
        if proc.returncode != 0:
            reasons.append(f"check_architecture exited with status {proc.returncode}")
        if "backend architecture: PASS" not in proc.stdout:
            reasons.append("check_architecture output missing PASS marker")
        if engine_loc is None or engine_budget is None:
            reasons.append("failed to parse runtime/engine LOC from check_architecture")
        elif engine_loc > engine_budget:
            reasons.append(
                f"runtime/engine LOC {engine_loc} exceeds budget {engine_budget}"
            )
        for domain, loc in sorted(domain_locs.items()):
            budget = domain_budgets[domain]
            if loc > budget:
                reasons.append(f"{domain} LOC {loc} exceeds budget {budget}")
        reasons.extend(errors)
        passed = len(reasons) == 0
        if passed:
            reasons.append(
                f"tier0 passed (engine {engine_loc}/{engine_budget}, "
                f"domains={len(domain_locs)})"
            )
        return Tier0Result(
            passed=passed,
            engine_loc=engine_loc,
            engine_budget=engine_budget,
            domain_locs=domain_locs,
            domain_budgets=domain_budgets,
            returncode=proc.returncode,
            errors=errors,
            reasons=reasons,
        )

    def eval_tier1(
        self,
        track: str,
        *,
        baseline_digest: str | dict[str, Any] | None = None,
        candidate_digest: str | dict[str, Any] | None = None,
        reference_logits: Path | str | None = None,
        candidate_logits: Path | str | None = None,
        logit_summary: dict[str, Any] | None = None,
        fp64_32lane_ok: bool = True,
    ) -> Tier1Result:
        """Dual-track numerical integrity gate: bit_exact or kl_bounded."""
        reasons: list[str] = []
        if not fp64_32lane_ok:
            reasons.append("fp64_32lane_ok is False")

        if track == "bit_exact":
            if baseline_digest is None or candidate_digest is None:
                reasons.append("bit_exact track requires both baseline and candidate digests")
                return Tier1Result(
                    passed=False,
                    track=track,
                    digest_match=False,
                    fp64_32lane_ok=fp64_32lane_ok,
                    reasons=reasons,
                )
            matched = baseline_digest == candidate_digest
            if not matched:
                reasons.append("bit_exact digest mismatch")
            if not reasons:
                reasons.append("bit_exact digest match")
            return Tier1Result(
                passed=matched and fp64_32lane_ok,
                track=track,
                digest_match=matched,
                fp64_32lane_ok=fp64_32lane_ok,
                reasons=reasons,
            )

        if track == "kl_bounded":
            summary = logit_summary
            if summary is None:
                if reference_logits is None or candidate_logits is None:
                    reasons.append(
                        "kl_bounded track requires reference_logits and candidate_logits "
                        "or precomputed logit_summary"
                    )
                    return Tier1Result(
                        passed=False,
                        track=track,
                        fp64_32lane_ok=fp64_32lane_ok,
                        reasons=reasons,
                    )
                try:
                    summary = logit_compare.compare(
                        Path(reference_logits), Path(candidate_logits)
                    )
                except (FileNotFoundError, OSError, ValueError) as exc:
                    reasons.append(f"logit_compare error: {exc}")
                    return Tier1Result(
                        passed=False,
                        track=track,
                        fp64_32lane_ok=fp64_32lane_ok,
                        reasons=reasons,
                    )

            top1 = float(summary["top1_agreement"])
            kl_mean = float(summary["kl_mean"])
            kl_p99 = float(summary["kl_p99"])
            kl_max = float(summary.get("kl_max", kl_p99))
            records = int(summary.get("records", 0))

            for label, val in (
                ("top1_agreement", top1),
                ("kl_mean", kl_mean),
                ("kl_p99", kl_p99),
            ):
                if not math.isfinite(val):
                    reasons.append(f"{label} is not finite: {val!r}")
            if math.isfinite(top1) and top1 < self.min_top1:
                reasons.append(f"top1_agreement {top1:.6f} < {self.min_top1}")
            if math.isfinite(kl_mean) and kl_mean > self.max_kl_mean:
                reasons.append(f"kl_mean {kl_mean:.3e} > {self.max_kl_mean:.3e}")
            if math.isfinite(kl_p99) and kl_p99 > self.max_kl_p99:
                reasons.append(f"kl_p99 {kl_p99:.3e} > {self.max_kl_p99:.3e}")

            passed = len(reasons) == 0
            if passed:
                reasons.append(
                    f"kl_bounded passed (top1={top1:.4f}, kl_mean={kl_mean:.3e}, "
                    f"kl_p99={kl_p99:.3e})"
                )
            return Tier1Result(
                passed=passed,
                track=track,
                top1_agreement=top1,
                kl_mean=kl_mean,
                kl_p99=kl_p99,
                kl_max=kl_max,
                records=records,
                fp64_32lane_ok=fp64_32lane_ok,
                reasons=reasons,
            )

        return Tier1Result(
            passed=False,
            track=track,
            fp64_32lane_ok=fp64_32lane_ok,
            reasons=[f"unsupported tier1 track: {track!r}"],
        )

    def eval_tier2(
        self,
        baseline_ms: Sequence[float] | Sequence[Sequence[float]],
        candidate_ms: Sequence[float] | Sequence[Sequence[float]],
        *,
        unit: str = "ms",
        per_metric_baseline: dict[str, float | Sequence[float]] | None = None,
        per_metric_candidate: dict[str, float | Sequence[float]] | None = None,
        metric_units: dict[str, str] | None = None,
        seed: int | None = None,
        n_boot: int | None = None,
    ) -> Tier2Result:
        """ABBA spread check (noise <= 0.05) + Bootstrap 95% CI speedup > +1.0% +
        per-metric 256K non-regression guard (> -0.5%)."""
        b_r1, b_r4, b_flat = _normalize_abba_side(baseline_ms, unit)
        c_r2, c_r3, c_flat = _normalize_abba_side(candidate_ms, unit)

        abba_res = abba.compare_samples([b_r1, c_r2, c_r3, b_r4])
        baseline_val = float(abba_res["baseline"])
        candidate_val = float(abba_res["candidate"])
        abba_noise = float(abba_res["noise"])
        abba_regression = float(abba_res["regression"])
        abba_verdict = str(abba_res["verdict"])

        speedup = _speedup_pct(baseline_val, candidate_val)
        ci_low, ci_high = _bootstrap_speedup_ci(
            b_flat,
            c_flat,
            seed=self.bootstrap_seed if seed is None else seed,
            n_boot=self.bootstrap_n if n_boot is None else n_boot,
        )

        metric_deltas_pct: dict[str, float] = {}
        worst_regression_pct: float | None = None
        metric_reasons: list[str] = []

        if per_metric_baseline is not None or per_metric_candidate is not None:
            base_map = per_metric_baseline or {}
            cand_map = per_metric_candidate or {}
            if set(base_map) != set(cand_map):
                missing_b = sorted(set(cand_map) - set(base_map))
                missing_c = sorted(set(base_map) - set(cand_map))
                metric_reasons.append(
                    f"mismatched per-metric keys (missing baseline={missing_b}, "
                    f"missing candidate={missing_c})"
                )
            for key in sorted(set(base_map) & set(cand_map)):
                m_unit = (metric_units or {}).get(key, unit)
                b_raw = base_map[key]
                c_raw = cand_map[key]
                b_list = (
                    _convert_series(b_raw, m_unit)
                    if isinstance(b_raw, (list, tuple))
                    else [_to_ms(float(b_raw), m_unit)]
                )
                c_list = (
                    _convert_series(c_raw, m_unit)
                    if isinstance(c_raw, (list, tuple))
                    else [_to_ms(float(c_raw), m_unit)]
                )
                delta = _speedup_pct(float(np.mean(b_list)), float(np.mean(c_list)))
                metric_deltas_pct[key] = delta
                if worst_regression_pct is None or delta < worst_regression_pct:
                    worst_regression_pct = delta
                if delta < -self.max_metric_regression_pct:
                    metric_reasons.append(
                        f"256K metric {key!r} regressed {delta:+.2f}% "
                        f"(< -{self.max_metric_regression_pct:.2f}%)"
                    )

        reasons: list[str] = []
        if metric_reasons:
            reasons.extend(metric_reasons)
            verdict = REJECT
        elif abba_noise > self.max_abba_noise or abba_verdict == abba.INCONCLUSIVE:
            reasons.append(
                f"ABBA noise {abba_noise:.2%} exceeds {self.max_abba_noise:.2%} (rerun idle)"
            )
            verdict = INCONCLUSIVE
        elif abba_verdict == abba.FAIL:
            reasons.append(
                f"ABBA regression {abba_regression:+.2%} failed bound {abba_res['bound']:.2%}"
            )
            verdict = REJECT
        elif ci_high < 0.0 or speedup <= -self.max_metric_regression_pct:
            reasons.append(
                f"statistically significant slowdown: speedup {speedup:+.2f}% "
                f"(95% CI [{ci_low:+.2f}%, {ci_high:+.2f}%])"
            )
            verdict = REJECT
        elif ci_low > self.min_ci_speedup_pct:
            reasons.append(
                f"net speedup {speedup:+.2f}% with 95% CI [{ci_low:+.2f}%, {ci_high:+.2f}%] "
                f"> +{self.min_ci_speedup_pct:.2f}% and ABBA noise {abba_noise:.2%}"
            )
            verdict = PROMOTE
        else:
            reasons.append(
                f"95% CI lower bound {ci_low:+.2f}% <= +{self.min_ci_speedup_pct:.2f}% "
                f"(speedup {speedup:+.2f}%, noise {abba_noise:.2%})"
            )
            verdict = INCONCLUSIVE

        return Tier2Result(
            verdict=verdict,
            passed=verdict == PROMOTE,
            baseline_ms=baseline_val,
            candidate_ms=candidate_val,
            speedup_pct=speedup,
            ci_low_pct=ci_low,
            ci_high_pct=ci_high,
            abba_noise=abba_noise,
            abba_regression=abba_regression,
            abba_verdict=abba_verdict,
            metric_deltas_pct=metric_deltas_pct,
            worst_regression_pct=worst_regression_pct,
            reasons=reasons,
        )

    def load_holdout(
        self,
        holdout_dir: Path | str = DEFAULT_HOLDOUT_DIR,
        *,
        repo_root: Path | str | None = None,
    ) -> HoldoutSuite:
        """Load out-of-repo blind multi-distribution prompt specs, ensuring the
        directory lives strictly outside the git repository."""
        resolved_dir = Path(holdout_dir).expanduser().resolve()
        root = (
            Path(repo_root).resolve()
            if repo_root is not None
            else Path(__file__).resolve().parents[2]
        )
        if resolved_dir.is_relative_to(root):
            raise ValueError(
                f"holdout_dir {resolved_dir} must live outside git repo {root}"
            )
        prompt_file = resolved_dir / DEFAULT_HOLDOUT_FILE
        if not prompt_file.is_file():
            raise FileNotFoundError(f"holdout prompt spec not found: {prompt_file}")

        raw_bytes = prompt_file.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        payload = json.loads(raw_bytes.decode("utf-8"))
        distributions = payload.get("distributions")
        if not isinstance(distributions, list) or not distributions:
            raise ValueError(f"{prompt_file}: 'distributions' must be a non-empty list")

        categories: list[str] = []
        total_cases = 0
        by_category: dict[str, dict[str, Any]] = {}
        for dist in distributions:
            cat = dist.get("category")
            cases = dist.get("cases")
            if not isinstance(cat, str) or not isinstance(cases, list) or not cases:
                raise ValueError(f"{prompt_file}: invalid distribution entry {dist!r}")
            categories.append(cat)
            total_cases += len(cases)
            by_category[cat] = dist

        missing = [c for c in REQUIRED_HOLDOUT_CATEGORIES if c not in by_category]
        if missing:
            raise ValueError(f"{prompt_file}: missing holdout categories {missing}")

        long_ctx = by_category["non_shared_long_context"]
        if long_ctx.get("prefix_sharing") is not False:
            raise ValueError(
                f"{prompt_file}: non_shared_long_context must disable prefix_sharing"
            )
        ctx_range = long_ctx.get("target_context_tokens_range", [])
        if len(ctx_range) != 2 or ctx_range[0] < 65536 or ctx_range[1] < 262144:
            raise ValueError(
                f"{prompt_file}: non_shared_long_context range must cover 64K-256K"
            )

        agent_dist = by_category["agent_tool_use"]
        if not any(
            case.get("tools")
            or any(m.get("role") == "tool" for m in case.get("messages", []))
            for case in agent_dist["cases"]
        ):
            raise ValueError(
                f"{prompt_file}: agent_tool_use cases must include multi-turn tool calls"
            )

        sampled_dist = by_category["non_greedy_sampling"]
        sampling = sampled_dist.get("sampling", {})
        if abs(float(sampling.get("temperature", 0.0)) - 0.6) > 1e-9:
            raise ValueError(
                f"{prompt_file}: non_greedy_sampling must specify temperature=0.6"
            )

        return HoldoutSuite(
            version=int(payload.get("version", 1)),
            source_path=str(prompt_file),
            sha256=digest,
            categories=categories,
            total_cases=total_cases,
            distributions=distributions,
        )

    def eval_holdout(
        self,
        baseline_scores: dict[str, float | Sequence[float]],
        candidate_scores: dict[str, float | Sequence[float]],
        *,
        holdout_dir: Path | str = DEFAULT_HOLDOUT_DIR,
        repo_root: Path | str | None = None,
        unit: str = "ms",
    ) -> HoldoutResult:
        """Verify candidate against out-of-repo multi-distribution holdout scores."""
        suite = self.load_holdout(holdout_dir, repo_root=repo_root)
        reasons: list[str] = []
        per_dist: dict[str, dict[str, Any]] = {}

        missing_cats = [
            cat
            for cat in suite.categories
            if cat not in baseline_scores or cat not in candidate_scores
        ]
        if missing_cats:
            reasons.append(f"missing holdout distribution scores for {missing_cats}")
            return HoldoutResult(
                verdict=INCONCLUSIVE,
                passed=False,
                categories_checked=sorted(set(baseline_scores) & set(candidate_scores)),
                total_cases=suite.total_cases,
                per_distribution=per_dist,
                reasons=reasons,
            )

        regressed = False
        for cat in suite.categories:
            b_raw = baseline_scores[cat]
            c_raw = candidate_scores[cat]
            b_list = (
                _convert_series(b_raw, unit)
                if isinstance(b_raw, (list, tuple))
                else [_to_ms(float(b_raw), unit)]
            )
            c_list = (
                _convert_series(c_raw, unit)
                if isinstance(c_raw, (list, tuple))
                else [_to_ms(float(c_raw), unit)]
            )
            delta = _speedup_pct(float(np.mean(b_list)), float(np.mean(c_list)))
            per_dist[cat] = {
                "baseline_ms": float(np.mean(b_list)),
                "candidate_ms": float(np.mean(c_list)),
                "delta_pct": delta,
            }
            if delta < -self.max_metric_regression_pct:
                regressed = True
                reasons.append(
                    f"holdout category {cat!r} regressed {delta:+.2f}% "
                    f"(< -{self.max_metric_regression_pct:.2f}%)"
                )

        if regressed:
            return HoldoutResult(
                verdict=REJECT,
                passed=False,
                categories_checked=list(suite.categories),
                total_cases=suite.total_cases,
                per_distribution=per_dist,
                reasons=reasons,
            )

        reasons.append(
            f"holdout passed across {len(suite.categories)} distributions "
            f"({suite.total_cases} cases)"
        )
        return HoldoutResult(
            verdict=PROMOTE,
            passed=True,
            categories_checked=list(suite.categories),
            total_cases=suite.total_cases,
            per_distribution=per_dist,
            reasons=reasons,
        )

    def eval_competitor(
        self,
        splash_score: float,
        competitor_scores: dict[str, float],
        *,
        track: str = "m5u_256gb_256k",
        higher_is_better: bool = True,
    ) -> CompetitorResult:
        """C-06 same-weight competitor supremacy check."""
        if not _is_positive_finite(splash_score):
            raise ValueError(f"splash_score must be positive finite, got {splash_score!r}")
        if not competitor_scores:
            raise ValueError("competitor_scores must not be empty")
        for name, score in competitor_scores.items():
            if not _is_positive_finite(score):
                raise ValueError(f"competitor {name!r} score must be positive finite, got {score!r}")

        if higher_is_better:
            best_name, best_score = max(competitor_scores.items(), key=lambda kv: kv[1])
            passed = splash_score > best_score
            margin_pct = (splash_score / best_score - 1.0) * 100.0
        else:
            best_name, best_score = min(competitor_scores.items(), key=lambda kv: kv[1])
            passed = splash_score < best_score
            margin_pct = (best_score / splash_score - 1.0) * 100.0

        reasons = (
            [
                f"C-06 passed on {track}: Splash {splash_score:.3f} leads "
                f"best competitor {best_name} ({best_score:.3f}) by {margin_pct:+.2f}%"
            ]
            if passed
            else [
                f"C-06 failed on {track}: Splash {splash_score:.3f} trails "
                f"{best_name} ({best_score:.3f}) by {margin_pct:+.2f}%"
            ]
        )
        return CompetitorResult(
            passed=passed,
            track=track,
            splash_score=float(splash_score),
            competitors={k: float(v) for k, v in competitor_scores.items()},
            margin_pct=float(margin_pct),
            reasons=reasons,
        )

    def decide(
        self,
        *,
        tier0: Tier0Result | None = None,
        tier1: Tier1Result | None = None,
        tier2: Tier2Result | None = None,
        holdout: HoldoutResult | HoldoutSuite | None = None,
        competitor: CompetitorResult | None = None,
        require_holdout: bool = False,
        require_competitor: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> Verdict:
        """Aggregate Tier-0, Tier-1, Tier-2, Holdout, and optional C-06 into a Verdict."""
        reasons: list[str] = []
        rejected = False
        inconclusive = False

        if tier0 is None:
            inconclusive = True
            reasons.append("tier0 result missing")
        else:
            reasons.extend(tier0.reasons)
            if not tier0.passed:
                rejected = True

        if tier1 is None:
            inconclusive = True
            reasons.append("tier1 result missing")
        else:
            reasons.extend(tier1.reasons)
            if not tier1.passed:
                rejected = True

        if tier2 is None:
            inconclusive = True
            reasons.append("tier2 result missing")
        else:
            reasons.extend(tier2.reasons)
            if tier2.verdict == REJECT:
                rejected = True
            elif tier2.verdict == INCONCLUSIVE:
                inconclusive = True

        holdout_dict: dict[str, Any] | None = None
        if holdout is None:
            if require_holdout:
                inconclusive = True
                reasons.append("holdout evaluation missing")
        elif isinstance(holdout, HoldoutSuite):
            holdout_dict = {
                "loaded": True,
                "source_path": holdout.source_path,
                "sha256": holdout.sha256,
                "categories": holdout.categories,
                "total_cases": holdout.total_cases,
            }
            if require_holdout:
                inconclusive = True
                reasons.append("holdout suite loaded without evaluation scores")
            else:
                reasons.append(
                    f"holdout suite verified ({len(holdout.categories)} distributions, "
                    f"{holdout.total_cases} cases)"
                )
        else:
            holdout_dict = holdout.to_dict()
            reasons.extend(holdout.reasons)
            if holdout.verdict == REJECT or not holdout.passed:
                if holdout.verdict == INCONCLUSIVE:
                    inconclusive = True
                else:
                    rejected = True

        if competitor is None:
            if require_competitor:
                inconclusive = True
                reasons.append("C-06 competitor check missing")
        else:
            reasons.extend(competitor.reasons)
            if not competitor.passed:
                rejected = True

        if rejected:
            decision = REJECT
        elif inconclusive:
            decision = INCONCLUSIVE
        else:
            decision = PROMOTE

        return Verdict(
            decision=decision,
            reasons=reasons,
            tier0=tier0.to_dict() if tier0 is not None else None,
            tier1=tier1.to_dict() if tier1 is not None else None,
            tier2=tier2.to_dict() if tier2 is not None else None,
            holdout=holdout_dict,
            competitor=competitor.to_dict() if competitor is not None else None,
            metadata=dict(metadata) if metadata else {},
        )
