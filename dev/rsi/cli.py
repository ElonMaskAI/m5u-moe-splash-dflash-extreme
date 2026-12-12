"""CLI control plane for Splash M5 Ultra Scheme B RSI (C-04 enforced)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .arbiter import (
    ArbiterConfig,
    ArbiterFSM,
    CandidateStatus,
    EvalCandidate,
    EvalQueue,
)
from .ledger import LedgerStore
from .profiler import parse_decode_profile, top_k_hotspots


def enforce_c04_guard(
    *, branch: str | None = None, command: Sequence[str] = ()
) -> None:
    """Enforce C-04: never touch main, git push, or wrangler deployment."""
    if branch is not None and branch.strip() == "main":
        raise ValueError("C-04 guardrail: branch must never be main")
    joined = " ".join(command).lower()
    if "wrangler" in joined:
        raise ValueError("C-04 guardrail: wrangler deployment is forbidden")
    for idx, tok in enumerate(command):
        if tok == "git" and idx + 1 < len(command) and command[idx + 1] == "push":
            raise ValueError("C-04 guardrail: git push is forbidden")
        if (
            tok == "git"
            and idx + 2 < len(command)
            and command[idx + 1] in ("checkout", "switch", "merge", "rebase")
            and command[idx + 2] == "main"
        ):
            raise ValueError("C-04 guardrail: mutating main branch is forbidden")


def _build_config(args: argparse.Namespace) -> ArbiterConfig:
    repo_root = Path(args.repo_root).resolve()
    return ArbiterConfig(
        repo_root=repo_root,
        state_path=Path(args.state_path),
        queue_dir=Path(args.queue_dir),
        lease_path=Path(args.lease_path).expanduser(),
    )


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    fsm = ArbiterFSM(cfg)
    ledger = LedgerStore(args.ledger_path)
    payload = {
        "status": fsm.status_report(),
        "ledger_summary": ledger.summary_stats(),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_ledger(args: argparse.Namespace) -> int:
    store = LedgerStore(args.ledger_path)
    if args.stats:
        print(json.dumps(store.summary_stats(), indent=2, sort_keys=True))
        return 0
    if args.check_dup:
        match = store.find_duplicate(
            idea_key=args.idea_key,
            diff_sha=args.diff_sha,
            anchor_sig=args.anchor_sig,
        )
        print(
            json.dumps(
                {
                    "duplicate": match is not None,
                    "match": match.to_dict() if match is not None else None,
                },
                indent=2,
            )
        )
        return 0
    entries = store.query(
        source=args.source,
        status=args.status,
        loop_tier=args.loop_tier,
        cycle_id=args.cycle_id,
        hypothesis_id=args.hypothesis_id,
        limit=args.limit,
    )
    print(json.dumps([e.to_dict() for e in entries], indent=2))
    return 0


def _cmd_profile_parse(args: argparse.Namespace) -> int:
    if args.file == "-":
        raw_text = sys.stdin.read()
    else:
        raw_text = Path(args.file).read_text(encoding="utf-8")
    report = parse_decode_profile(raw_text)
    if args.full:
        payload: Any = report.to_json_dict(top_k=args.top_k, section=args.section)
    else:
        payload = {
            "top_k": top_k_hotspots(report, k=args.top_k, section=args.section)
        }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_enqueue(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("enqueue requires a command after --cmd")
    enforce_c04_guard(branch=args.branch, command=cmd)
    queue = EvalQueue(args.queue_dir)
    item = queue.enqueue(
        EvalCandidate(
            candidate_id=args.candidate_id,
            hypothesis_id=args.hypothesis_id,
            branch=args.branch,
            command=cmd,
            worktree_path=args.worktree,
            timeout_s=args.timeout,
        )
    )
    print(json.dumps(item.to_dict(), indent=2))
    return 0


def _cmd_drain(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    fsm = ArbiterFSM(cfg)
    if args.dry_run:
        queued = fsm.queue.list_queued()
        if args.max_batch is not None:
            queued = queued[: args.max_batch]
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "state": fsm.state.value,
                    "would_drain": [item.candidate_id for item in queued],
                },
                indent=2,
            )
        )
        return 0
    result = fsm.drain(max_batch=args.max_batch)
    print(json.dumps(result, indent=2))
    return 0


def _cmd_recover(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    fsm = ArbiterFSM(cfg)
    if args.dry_run:
        running = [
            item.candidate_id
            for item in fsm.queue.list_all()
            if item.status == CandidateStatus.RUNNING.value
        ]
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "state": fsm.state.value,
                    "lease": fsm.lease.read_unmanaged(),
                    "running_candidates": running,
                },
                indent=2,
            )
        )
        return 0
    result = fsm.recover()
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m dev.rsi.cli",
        description="Splash M5 Ultra Scheme B RSI CLI",
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--ledger-path", default=str(LedgerStore.DEFAULT_PATH))
    parser.add_argument("--state-path", default="audit/.rsi-arbiter.json")
    parser.add_argument("--queue-dir", default=str(EvalQueue.DEFAULT_DIR))
    parser.add_argument(
        "--lease-path",
        default=str(Path.home() / ".config" / "splash-rsi" / "arbiter.lease"),
    )

    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_status = sub.add_parser("status", help="Show arbiter, queue, and ledger status")
    p_status.set_defaults(func=_cmd_status)

    p_ledger = sub.add_parser("ledger", help="Inspect or query the RSI ledger")
    p_ledger.add_argument("--source")
    p_ledger.add_argument("--status")
    p_ledger.add_argument("--loop-tier")
    p_ledger.add_argument("--cycle-id")
    p_ledger.add_argument("--hypothesis-id")
    p_ledger.add_argument("--limit", type=int)
    p_ledger.add_argument("--stats", action="store_true")
    p_ledger.add_argument("--check-dup", action="store_true")
    p_ledger.add_argument("--idea-key")
    p_ledger.add_argument("--diff-sha")
    p_ledger.add_argument("--anchor-sig")
    p_ledger.set_defaults(func=_cmd_ledger)

    p_prof = sub.add_parser(
        "profile-parse", help="Parse decode-profile --attribute on [--census on] output"
    )
    p_prof.add_argument("--file", default="-")
    p_prof.add_argument("--top-k", type=int, default=5)
    p_prof.add_argument("--section")
    p_prof.add_argument("--full", action="store_true")
    p_prof.set_defaults(func=_cmd_profile_parse)

    p_enq = sub.add_parser("enqueue", help="Enqueue an isolated candidate for evaluation")
    p_enq.add_argument("--candidate-id", required=True)
    p_enq.add_argument("--hypothesis-id", required=True)
    p_enq.add_argument("--branch", required=True)
    p_enq.add_argument("--worktree")
    p_enq.add_argument("--timeout", type=float, default=600.0)
    p_enq.add_argument("--cmd", nargs=argparse.REMAINDER, required=True)
    p_enq.set_defaults(func=_cmd_enqueue)

    p_drain = sub.add_parser(
        "drain", help="Drain EvalQueue in one exclusive GPU window and restore :8000"
    )
    p_drain.add_argument("--max-batch", type=int)
    p_drain.add_argument("--dry-run", action="store_true")
    p_drain.set_defaults(func=_cmd_drain)

    p_rec = sub.add_parser(
        "recover", help="Recover interrupted queue items and restore :8000"
    )
    p_rec.add_argument("--dry-run", action="store_true")
    p_rec.set_defaults(func=_cmd_recover)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
