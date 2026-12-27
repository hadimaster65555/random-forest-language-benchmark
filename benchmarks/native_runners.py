"""Helpers for the native Rust, V, Odin, and Kova random forest runners."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin"
NATIVE_ENGINES = ("rust", "v", "odin", "kova")
DEFAULT_ENGINES = ("blood", "scikit-learn", "ranger")
ALL_ENGINES = DEFAULT_ENGINES + NATIVE_ENGINES


def parse_engines(text: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    if not names:
        raise ValueError("at least one engine is required")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate engine in list: {text}")
    unknown = [name for name in names if name not in ALL_ENGINES]
    if unknown:
        raise ValueError(
            f"unknown engine(s) {', '.join(unknown)}; choose from {', '.join(ALL_ENGINES)}"
        )
    return names


def runner_path(engine: str) -> Path:
    return BIN_DIR / f"rf_runner_{engine}"


def report_variant(
    engines: tuple[str, ...] | list[str],
    threads: int,
    default_engines: tuple[str, ...] | list[str],
) -> str:
    """Return the output suffix for a full, multi-language, or subset run."""
    names = tuple(engines)
    if names == tuple(default_engines):
        suffix = ""
    elif names == tuple(ALL_ENGINES):
        suffix = "_lang"
    else:
        slug = "_".join(name.replace("-", "_") for name in names)
        suffix = f"_subset_{slug}"
    if threads > 1:
        suffix += "_mt"
    return suffix


def _find_odin() -> str:
    candidates = [
        os.environ.get("ODIN_BIN"),
        shutil.which("odin"),
        str(Path.home() / ".local" / "bin" / "odin"),
        str(Path.home() / ".local" / "share" / "odin" / "odin"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError(
        "Odin compiler not found; install it or set ODIN_BIN"
    )


def _find_kova() -> str:
    candidates = [
        os.environ.get("KOVA_BIN"),
        shutil.which("kova"),
        str(Path.home() / ".local" / "bin" / "kova"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError(
        "Kova compiler not found; install it or set KOVA_BIN"
    )


def _run_build(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "native runner build failed:\n"
            + " ".join(cmd)
            + "\n"
            + proc.stdout
            + proc.stderr
        )


def build_native(engine: str) -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    if engine == "rust":
        _run_build(
            ["cargo", "build", "--release"],
            ROOT / "benchmarks" / "native" / "rust_rf",
        )
        shutil.copy2(
            ROOT / "benchmarks" / "native" / "rust_rf" / "target" / "release" / "rf_runner_rust",
            runner_path("rust"),
        )
    elif engine == "v":
        compiler = os.environ.get("V_BIN") or shutil.which("v")
        if not compiler:
            raise RuntimeError("V compiler not found; install it or set V_BIN")
        _run_build(
            [
                compiler,
                "-prod",
                "-cflags",
                "-ffp-contract=off",
                "-o",
                str(runner_path("v")),
                str(ROOT / "benchmarks" / "native" / "v_rf" / "rf_runner.v"),
            ],
            ROOT,
        )
    elif engine == "odin":
        compiler = _find_odin()
        _run_build(
            [
                compiler,
                "build",
                str(ROOT / "benchmarks" / "native" / "odin_rf"),
                "-o:speed",
                f"-out:{runner_path('odin')}",
            ],
            ROOT,
        )
    elif engine == "kova":
        compiler = _find_kova()
        _run_build(
            [
                compiler,
                "build",
                "--release",
                f"--out-dir={BIN_DIR}",
                str(ROOT / "benchmarks" / "native" / "kova_rf"),
            ],
            ROOT,
        )
    else:
        raise ValueError(f"unknown native engine: {engine}")


def native_version(engine: str) -> str:
    if engine == "rust":
        return _command(["rustc", "--version"]) or "unknown"
    if engine == "v":
        compiler = os.environ.get("V_BIN") or shutil.which("v") or "v"
        return _command([compiler, "version"]) or "unknown"
    if engine == "odin":
        compiler = _find_odin()
        return _command([compiler, "version"]) or "unknown"
    if engine == "kova":
        compiler = _find_kova()
        return _command([compiler, "version"]) or "unknown"
    raise ValueError(f"unknown native engine: {engine}")


def _command(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None
