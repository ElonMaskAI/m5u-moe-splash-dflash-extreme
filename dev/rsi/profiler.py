"""Zero-intrusion parser for decode-profile --attribute on [--census on] stdout."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Exact formats emitted by dev/benchmarks/decode_profile.mm:138-145,273-302.
ATTR_HEADER_RE = re.compile(
    r"^==\s+(?P<title>.+?):\s+(?P<fused_ms>-?\d+(?:\.\d+)?)\s+ms\s+fused,\s+"
    r"(?P<separate_ms>-?\d+(?:\.\d+)?)\s+ms\s+as\s+(?P<dispatches>\d+)\s+"
    r"separate\s+dispatches\s+==$"
)
ATTR_COLS_RE = re.compile(r"^pipeline\s+count\s+gpu_ms\s+share$")
ATTR_ROW_RE = re.compile(
    r"^(?P<pipeline>\S+)\s+(?P<count>-?\d+(?:\.\d+)?)\s+"
    r"(?P<gpu_ms>-?\d+(?:\.\d+)?)\s+"
    r"(?P<share_pct>-?(?:\d+(?:\.\d+)?|nan|inf))%$",
    re.IGNORECASE,
)

CENSUS_HEADER_RE = re.compile(
    r"^==\s+(?P<title>.+?)\s+fused\s+census:\s+(?P<cycles>\d+)\s+cycles\s+of\s+"
    r"(?P<dispatches>\d+)\s+dispatches;\s+the\s+cycle\s+"
    r"(?P<fused_ms>-?\d+(?:\.\d+)?)\s+ms\s+fused,\s+"
    r"(?P<captured_ms>-?\d+(?:\.\d+)?)\s+ms\s+as\s+a\s+captured\s+cycle\s+"
    r"\((?P<least_ms>-?\d+(?:\.\d+)?)-(?P<most_ms>-?\d+(?:\.\d+)?)\),\s+"
    r"(?P<alone_ms>-?\d+(?:\.\d+)?)\s+ms\s+as\s+each\s+pipeline\s+alone\s+==$"
)
CENSUS_COLS_RE = re.compile(
    r"^pipeline\s+count\s+fused_us\s+fused_ms\s+least_ms\s+most_ms\s+replayed_us\s+ratio$"
)
CENSUS_ROW_RE = re.compile(
    r"^(?P<pipeline>\S+?)(?P<indirect>\s+~)?\s+"
    r"(?P<count>-?\d+(?:\.\d+)?)\s+"
    r"(?P<fused_us>-?\d+(?:\.\d+)?)\s+"
    r"(?P<fused_ms>-?\d+(?:\.\d+)?)\s+"
    r"(?P<least_ms>-?\d+(?:\.\d+)?)\s+"
    r"(?P<most_ms>-?\d+(?:\.\d+)?)"
    r"(?:\s+(?P<replayed_us>-?\d+(?:\.\d+)?)\s+(?P<ratio>-?\d+(?:\.\d+)?))?$"
)


def _safe_float(raw: str) -> float:
    val = float(raw)
    return val if math.isfinite(val) else 0.0


@dataclass(slots=True)
class AttributionRow:
    pipeline: str
    count: float
    gpu_ms: float
    share_pct: float


@dataclass(slots=True)
class AttributionSection:
    title: str
    fused_ms: float
    separate_ms: float
    separate_dispatches: int
    rows: list[AttributionRow] = field(default_factory=list)


@dataclass(slots=True)
class CensusRow:
    pipeline: str
    indirect: bool
    count: float
    fused_us: float
    fused_ms: float
    least_ms: float
    most_ms: float
    replayed_us: float | None = None
    ratio: float | None = None


@dataclass(slots=True)
class CensusSection:
    title: str
    cycles: int
    dispatches: int
    fused_ms: float
    captured_ms: float
    captured_least_ms: float
    captured_most_ms: float
    alone_ms: float
    rows: list[CensusRow] = field(default_factory=list)


@dataclass(slots=True)
class OperatorHotspot:
    pipeline: str
    count: float
    gpu_ms: float
    share_pct: float
    fused_ms: float
    separate_ms: float
    section: str = ""
    census: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "pipeline": self.pipeline,
            "count": self.count,
            "gpu_ms": self.gpu_ms,
            "share_pct": self.share_pct,
            "fused_ms": self.fused_ms,
            "separate_ms": self.separate_ms,
            "section": self.section,
        }
        if self.census is not None:
            payload["census"] = self.census
        return payload


@dataclass(slots=True)
class ProfileReport:
    attribution_sections: list[AttributionSection] = field(default_factory=list)
    census_sections: list[CensusSection] = field(default_factory=list)

    def top_k(self, k: int = 5, *, section: str | None = None) -> list[OperatorHotspot]:
        if k <= 0:
            return []

        census_index: dict[tuple[str, str], CensusRow] = {
            (cs.title, row.pipeline): row
            for cs in self.census_sections
            for row in cs.rows
        }

        hotspots: list[OperatorHotspot] = []
        if self.attribution_sections:
            for sec in self.attribution_sections:
                if section is not None and section.lower() not in sec.title.lower():
                    continue
                for row in sec.rows:
                    matched_census = census_index.get((sec.title, row.pipeline))
                    hotspots.append(
                        OperatorHotspot(
                            pipeline=row.pipeline,
                            count=row.count,
                            gpu_ms=row.gpu_ms,
                            share_pct=row.share_pct,
                            fused_ms=sec.fused_ms,
                            separate_ms=sec.separate_ms,
                            section=sec.title,
                            census=(
                                asdict(matched_census)
                                if matched_census is not None
                                else None
                            ),
                        )
                    )
        else:
            for cs in self.census_sections:
                if section is not None and section.lower() not in cs.title.lower():
                    continue
                denom = cs.alone_ms if cs.alone_ms > 0.0 else 0.0
                for row in cs.rows:
                    share = round((row.fused_ms / denom) * 100.0, 1) if denom else 0.0
                    hotspots.append(
                        OperatorHotspot(
                            pipeline=row.pipeline,
                            count=row.count,
                            gpu_ms=row.fused_ms,
                            share_pct=share,
                            fused_ms=cs.fused_ms,
                            separate_ms=cs.alone_ms,
                            section=cs.title,
                            census=asdict(row),
                        )
                    )

        hotspots.sort(
            key=lambda item: (-item.gpu_ms, -item.share_pct, item.pipeline)
        )
        return hotspots[:k]

    def to_json_dict(
        self, *, top_k: int = 5, section: str | None = None
    ) -> dict[str, Any]:
        return {
            "top_k": [item.to_dict() for item in self.top_k(top_k, section=section)],
            "attribution_sections": [asdict(sec) for sec in self.attribution_sections],
            "census_sections": [asdict(sec) for sec in self.census_sections],
        }


def parse_decode_profile(text: str) -> ProfileReport:
    """Parse decode-profile stdout containing --attribute on and/or --census on."""
    report = ProfileReport()
    mode: str | None = None
    current_attr: AttributionSection | None = None
    current_census: CensusSection | None = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            mode = None
            current_attr = None
            current_census = None
            continue

        if match := CENSUS_HEADER_RE.match(line):
            current_attr = None
            current_census = CensusSection(
                title=match.group("title"),
                cycles=int(match.group("cycles")),
                dispatches=int(match.group("dispatches")),
                fused_ms=_safe_float(match.group("fused_ms")),
                captured_ms=_safe_float(match.group("captured_ms")),
                captured_least_ms=_safe_float(match.group("least_ms")),
                captured_most_ms=_safe_float(match.group("most_ms")),
                alone_ms=_safe_float(match.group("alone_ms")),
            )
            report.census_sections.append(current_census)
            mode = "census_header"
            continue

        if match := ATTR_HEADER_RE.match(line):
            current_census = None
            current_attr = AttributionSection(
                title=match.group("title"),
                fused_ms=_safe_float(match.group("fused_ms")),
                separate_ms=_safe_float(match.group("separate_ms")),
                separate_dispatches=int(match.group("dispatches")),
            )
            report.attribution_sections.append(current_attr)
            mode = "attr_header"
            continue

        if current_attr is not None:
            if ATTR_COLS_RE.match(line):
                mode = "attr_rows"
                continue
            if mode == "attr_rows" and (match := ATTR_ROW_RE.match(line)):
                current_attr.rows.append(
                    AttributionRow(
                        pipeline=match.group("pipeline"),
                        count=_safe_float(match.group("count")),
                        gpu_ms=_safe_float(match.group("gpu_ms")),
                        share_pct=_safe_float(match.group("share_pct")),
                    )
                )
                continue

        if current_census is not None:
            if CENSUS_COLS_RE.match(line):
                mode = "census_rows"
                continue
            if mode == "census_header" and line.startswith("routed experts "):
                continue
            if mode == "census_rows" and (match := CENSUS_ROW_RE.match(line)):
                replayed = match.group("replayed_us")
                ratio = match.group("ratio")
                current_census.rows.append(
                    CensusRow(
                        pipeline=match.group("pipeline"),
                        indirect=bool(match.group("indirect")),
                        count=_safe_float(match.group("count")),
                        fused_us=_safe_float(match.group("fused_us")),
                        fused_ms=_safe_float(match.group("fused_ms")),
                        least_ms=_safe_float(match.group("least_ms")),
                        most_ms=_safe_float(match.group("most_ms")),
                        replayed_us=_safe_float(replayed) if replayed is not None else None,
                        ratio=_safe_float(ratio) if ratio is not None else None,
                    )
                )
                continue

    return report


def top_k_hotspots(
    report_or_text: ProfileReport | str,
    k: int = 5,
    *,
    section: str | None = None,
) -> list[dict[str, Any]]:
    """Return structured Top-K hottest operator dictionaries from decode-profile output."""
    report = (
        parse_decode_profile(report_or_text)
        if isinstance(report_or_text, str)
        else report_or_text
    )
    return [item.to_dict() for item in report.top_k(k, section=section)]
