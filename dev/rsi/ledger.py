"""Append-only JSONL experiment ledger and deduplication index."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(slots=True)
class DedupKey:
    """Deduplication identifiers preventing repeated dead-end hypotheses."""

    diff_sha: str = ""
    anchor_sig: str = ""
    idea_key: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "diff_sha": self.diff_sha,
            "anchor_sig": self.anchor_sig,
            "idea_key": self.idea_key,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> DedupKey:
        if not data:
            return cls()
        return cls(
            diff_sha=str(data.get("diff_sha", "") or ""),
            anchor_sig=str(data.get("anchor_sig", "") or ""),
            idea_key=str(data.get("idea_key", "") or ""),
        )


@dataclass(slots=True)
class LedgerEntry:
    """Structured record of one RSI hypothesis or historical empirical lesson."""

    hypothesis_id: str
    source: str
    loop_tier: str
    status: str
    cycle_id: str = ""
    v: int = 1
    ts: str = field(default_factory=utc_now_iso)
    dedup: DedupKey = field(default_factory=DedupKey)
    delta_loc: dict[str, int] | int = field(default_factory=dict)
    pareto_vec: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, Any] = field(default_factory=dict)
    kill_reason: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "v": self.v,
            "ts": self.ts,
            "cycle_id": self.cycle_id,
            "hypothesis_id": self.hypothesis_id,
            "source": self.source,
            "loop_tier": self.loop_tier,
            "status": self.status,
            "dedup": self.dedup.to_dict(),
            "delta_loc": self.delta_loc,
            "pareto_vec": self.pareto_vec,
            "gates": self.gates,
            "kill_reason": self.kill_reason,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LedgerEntry:
        raw_delta = data.get("delta_loc", {})
        if isinstance(raw_delta, Mapping):
            delta_loc: dict[str, int] | int = {
                str(k): int(v) for k, v in raw_delta.items()
            }
        elif isinstance(raw_delta, int):
            delta_loc = raw_delta
        else:
            delta_loc = {}
        return cls(
            v=int(data.get("v", 1)),
            ts=str(data.get("ts") or utc_now_iso()),
            cycle_id=str(data.get("cycle_id", "") or ""),
            hypothesis_id=str(data["hypothesis_id"]),
            source=str(data["source"]),
            loop_tier=str(data.get("loop_tier", "") or ""),
            status=str(data["status"]),
            dedup=DedupKey.from_dict(data.get("dedup")),
            delta_loc=delta_loc,
            pareto_vec=dict(data.get("pareto_vec") or {}),
            gates=dict(data.get("gates") or {}),
            kill_reason=(
                str(data["kill_reason"]) if data.get("kill_reason") is not None else None
            ),
            meta=dict(data.get("meta") or {}),
        )


class LedgerStore:
    """Append-only JSONL persistence for RSI experiment outcomes."""

    DEFAULT_PATH = Path("audit/rsi-ledger.jsonl")

    def __init__(self, path: str | Path = DEFAULT_PATH) -> None:
        self.path = Path(path)

    def load(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        entries: list[LedgerEntry] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for lineno, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at {self.path}:{lineno}: {exc}"
                    ) from exc
                entries.append(LedgerEntry.from_dict(payload))
        return entries

    def append(self, entry: LedgerEntry | Mapping[str, Any]) -> LedgerEntry:
        record = (
            entry if isinstance(entry, LedgerEntry) else LedgerEntry.from_dict(entry)
        )
        if not record.hypothesis_id.strip():
            raise ValueError("LedgerEntry.hypothesis_id must be non-empty")
        if not record.source.strip():
            raise ValueError("LedgerEntry.source must be non-empty")
        if not record.status.strip():
            raise ValueError("LedgerEntry.status must be non-empty")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(record.to_dict(), ensure_ascii=False)
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0, os.SEEK_END)
                handle.write(serialized + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return record

    def find_duplicate(
        self,
        *,
        idea_key: str | None = None,
        diff_sha: str | None = None,
        anchor_sig: str | None = None,
        statuses: Collection[str] | None = None,
    ) -> LedgerEntry | None:
        wanted_statuses = {s.upper() for s in statuses} if statuses is not None else None
        norm_idea = (idea_key or "").strip()
        norm_diff = (diff_sha or "").strip()
        norm_anchor = (anchor_sig or "").strip()
        if not (norm_idea or norm_diff or norm_anchor):
            return None

        for entry in self.load():
            if wanted_statuses is not None and entry.status.upper() not in wanted_statuses:
                continue
            if norm_idea and entry.dedup.idea_key == norm_idea:
                return entry
            if norm_diff and entry.dedup.diff_sha == norm_diff:
                return entry
            if norm_anchor and entry.dedup.anchor_sig == norm_anchor:
                return entry
        return None

    def is_duplicate(
        self,
        *,
        idea_key: str | None = None,
        diff_sha: str | None = None,
        anchor_sig: str | None = None,
        statuses: Collection[str] | None = None,
    ) -> bool:
        return (
            self.find_duplicate(
                idea_key=idea_key,
                diff_sha=diff_sha,
                anchor_sig=anchor_sig,
                statuses=statuses,
            )
            is not None
        )

    def query(
        self,
        *,
        source: str | None = None,
        status: str | None = None,
        loop_tier: str | None = None,
        cycle_id: str | None = None,
        hypothesis_id: str | None = None,
        idea_key: str | None = None,
        limit: int | None = None,
    ) -> list[LedgerEntry]:
        results: list[LedgerEntry] = []
        status_norm = status.upper() if status is not None else None
        for entry in self.load():
            if source is not None and entry.source != source:
                continue
            if status_norm is not None and entry.status.upper() != status_norm:
                continue
            if loop_tier is not None and entry.loop_tier != loop_tier:
                continue
            if cycle_id is not None and entry.cycle_id != cycle_id:
                continue
            if hypothesis_id is not None and entry.hypothesis_id != hypothesis_id:
                continue
            if idea_key is not None and entry.dedup.idea_key != idea_key:
                continue
            results.append(entry)
            if limit is not None and len(results) >= limit:
                break
        return results

    def summary_stats(self) -> dict[str, Any]:
        entries = self.load()
        by_status: dict[str, int] = {}
        by_source: dict[str, dict[str, Any]] = {}

        for entry in entries:
            status_key = entry.status.upper()
            by_status[status_key] = by_status.get(status_key, 0) + 1

            bucket = by_source.setdefault(
                entry.source,
                {
                    "total": 0,
                    "accepted": 0,
                    "rejected": 0,
                    "falsified": 0,
                    "discovery": 0,
                    "evaluated": 0,
                    "hit_rate": 0.0,
                },
            )
            bucket["total"] += 1
            if status_key == "ACCEPTED":
                bucket["accepted"] += 1
                bucket["evaluated"] += 1
            elif status_key == "REJECTED":
                bucket["rejected"] += 1
                bucket["evaluated"] += 1
            elif status_key == "FALSIFIED":
                bucket["falsified"] += 1
                bucket["evaluated"] += 1
            elif status_key == "DISCOVERY":
                bucket["discovery"] += 1

        accepted_total = by_status.get("ACCEPTED", 0)
        rejected_total = by_status.get("REJECTED", 0)
        falsified_total = by_status.get("FALSIFIED", 0)
        evaluated_total = accepted_total + rejected_total + falsified_total

        for bucket in by_source.values():
            evaluated = bucket["evaluated"]
            bucket["hit_rate"] = (
                round(bucket["accepted"] / evaluated, 4) if evaluated > 0 else 0.0
            )

        return {
            "total": len(entries),
            "accepted": accepted_total,
            "rejected": rejected_total,
            "falsified": falsified_total,
            "discovery": by_status.get("DISCOVERY", 0),
            "evaluated": evaluated_total,
            "overall_hit_rate": (
                round(accepted_total / evaluated_total, 4)
                if evaluated_total > 0
                else 0.0
            ),
            "by_status": dict(sorted(by_status.items())),
            "by_source": dict(sorted(by_source.items())),
        }
