"""Ephemeral git worktree sandbox with APFS CoW build cloning (C-04)."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

_EXP_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
STALE_BUILD_ARTIFACTS: tuple[Path, ...] = (
    Path("build/splash"),
    Path("build/engine/BuildIdentity.hpp"),
    Path("build/engine/main.o"),
    Path("build/engine/build-identity.json"),
)


class SandboxCommandRunner(Protocol):
    """Injectable command runner for sandbox git/cp/make operations."""

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]: ...


def default_sandbox_runner(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=check,
        close_fds=True,
    )


def _normalize_exp_id(exp_id: str) -> str:
    cleaned = exp_id.strip().removeprefix("rsi/exp-")
    if not cleaned or not _EXP_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid experiment id: {exp_id!r}")
    return cleaned


@dataclass(slots=True)
class SandboxHandle:
    exp_id: str
    branch: str
    worktree_path: Path
    main_venv: Path
    cloned_with_cow: bool = False
    removed_artifacts: list[Path] = field(default_factory=list)


class WorktreeSandbox:
    """Provision and clean up isolated rsi/exp-<id> git worktrees."""

    def __init__(
        self,
        repo_root: str | Path,
        exp_id: str,
        *,
        base_ref: str = "HEAD",
        worktree_base: str | Path | None = None,
        main_venv: str | Path | None = None,
        runner: SandboxCommandRunner | None = None,
        copytree_fallback: Callable[[Path, Path], Any] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.exp_id = _normalize_exp_id(exp_id)
        self.branch = f"rsi/exp-{self.exp_id}"
        self.base_ref = base_ref
        if self.base_ref == "main" and self.branch == "main":  # pragma: no cover
            raise ValueError("Refusing to operate on main branch")
        base_dir = (
            Path(worktree_base).resolve()
            if worktree_base is not None
            else Path(tempfile.gettempdir()) / "splash-rsi-worktrees"
        )
        self.worktree_path = base_dir / f"exp-{self.exp_id}"
        self.main_venv = (
            Path(main_venv).resolve()
            if main_venv is not None
            else (self.repo_root / ".venv").resolve()
        )
        self._runner: SandboxCommandRunner = runner or default_sandbox_runner
        self._copytree_fallback = copytree_fallback
        self.handle: SandboxHandle | None = None

    def _clone_build_dir(self) -> bool:
        src_build = self.repo_root / "build"
        dst_build = self.worktree_path / "build"
        if not src_build.exists():
            return False
        if dst_build.exists():
            shutil.rmtree(dst_build)

        cow_proc = self._runner(
            ["cp", "-c", "-R", str(src_build), str(dst_build)],
            cwd=self.repo_root,
            check=False,
        )
        if cow_proc.returncode == 0:
            return True

        # Non-APFS or unsupported clonefile: clean partial dir and fall back cleanly.
        if dst_build.exists():
            shutil.rmtree(dst_build, ignore_errors=True)

        cp_proc = self._runner(
            ["cp", "-R", str(src_build), str(dst_build)],
            cwd=self.repo_root,
            check=False,
        )
        if cp_proc.returncode == 0:
            return False

        if self._copytree_fallback is not None:
            self._copytree_fallback(src_build, dst_build)
            return False
        shutil.copytree(src_build, dst_build, symlinks=True)
        return False

    def _strip_stale_build_artifacts(self) -> list[Path]:
        removed: list[Path] = []
        for rel in STALE_BUILD_ARTIFACTS:
            target = self.worktree_path / rel
            if target.exists() or target.is_symlink():
                target.unlink()
                removed.append(rel)
        # Never carry live serve locks or records into an isolated sandbox.
        runtime_dir = self.worktree_path / "build" / "runtime"
        if runtime_dir.is_dir():
            for lock_file in runtime_dir.glob("serve-*"):
                if lock_file.is_file() or lock_file.is_symlink():
                    lock_file.unlink()
        return removed

    def _assert_no_symlink_venv(self) -> None:
        wt_venv = self.worktree_path / ".venv"
        if wt_venv.is_symlink():
            raise RuntimeError(
                f"Forbidden symlinked .venv detected at {wt_venv}; pass VENV={self.main_venv} instead (Makefile:153-155)"
            )

    def provision(self) -> SandboxHandle:
        if not self.branch.startswith("rsi/exp-"):
            raise ValueError(f"Sandbox branch must start with rsi/exp-, got {self.branch!r}")
        self.worktree_path.parent.mkdir(parents=True, exist_ok=True)
        self._runner(
            [
                "git",
                "worktree",
                "add",
                "-b",
                self.branch,
                str(self.worktree_path),
                self.base_ref,
            ],
            cwd=self.repo_root,
            check=True,
        )
        self._assert_no_symlink_venv()
        cloned_cow = self._clone_build_dir()
        removed = self._strip_stale_build_artifacts()
        self.handle = SandboxHandle(
            exp_id=self.exp_id,
            branch=self.branch,
            worktree_path=self.worktree_path,
            main_venv=self.main_venv,
            cloned_with_cow=cloned_cow,
            removed_artifacts=removed,
        )
        return self.handle

    def make_command(
        self,
        targets: Sequence[str] = (),
        *,
        jobs: int | None = None,
        extra_vars: dict[str, str] | None = None,
    ) -> list[str]:
        """Build a make command passing VENV=<main>/.venv (never symlinking .venv)."""
        self._assert_no_symlink_venv()
        cmd = ["make"]
        if jobs is not None and jobs > 0:
            cmd.append(f"-j{jobs}")
        cmd.append(f"VENV={self.main_venv}")
        if extra_vars:
            for key, value in sorted(extra_vars.items()):
                if key == "VENV":
                    continue
                cmd.append(f"{key}={value}")
        cmd.extend(targets)
        return cmd

    def python_executable(self) -> Path:
        return self.main_venv / "bin" / "python"

    def cleanup(self) -> None:
        if not self.branch.startswith("rsi/exp-"):
            raise ValueError(f"Refusing to delete non-experiment branch {self.branch!r}")
        self._runner(
            ["git", "worktree", "remove", "--force", str(self.worktree_path)],
            cwd=self.repo_root,
            check=False,
        )
        if self.worktree_path.exists():
            shutil.rmtree(self.worktree_path, ignore_errors=True)
        self._runner(["git", "worktree", "prune"], cwd=self.repo_root, check=False)
        self._runner(
            ["git", "branch", "-D", self.branch],
            cwd=self.repo_root,
            check=False,
        )

    def __enter__(self) -> SandboxHandle:
        return self.provision()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.cleanup()
