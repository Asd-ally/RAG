"""Project acceptance runner for the local RAG system.

Quick mode:
    python run_acceptance.py

Full mode, including all manual integration checks:
    python run_acceptance.py --full
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


@dataclass
class StepResult:
    name: str
    returncode: int
    seconds: float
    output: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def _run(name: str, args: list[str], timeout: int) -> StepResult:
    start = time.time()
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    proc = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    return StepResult(name, proc.returncode, time.time() - start, proc.stdout)


def _print_result(result: StepResult) -> None:
    marker = "PASS" if result.ok else "FAIL"
    print(f"\n[{marker}] {result.name} ({result.seconds:.1f}s)")
    print(result.output.strip() or "(no output)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run generation and full OFD/RAG checks")
    parser.add_argument("--skip-llm", action="store_true", help="skip checks that call LLM APIs")
    args = parser.parse_args()

    steps: list[tuple[str, list[str], int]] = [
        ("offline pytest", [PYTHON, "-m", "pytest"], 120),
        ("python compile", [PYTHON, "-m", "py_compile", *[str(p) for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts]], 120),
        ("retrieval eval", [PYTHON, "tests/integration_retrieval_eval.py"], 180),
    ]

    if not args.skip_llm:
        steps.append(("generation eval", [PYTHON, "tests/integration_generation_eval.py"], 240))
        ofd_args = ["tests/integration_ofd_rag_acceptance.py", "--all"] if args.full else [
            "tests/integration_ofd_rag_acceptance.py",
            "--limit",
            "6",
        ]
        steps.append(("OFD/RAG acceptance", [PYTHON, *ofd_args], 300 if args.full else 180))

    results = []
    for name, cmd, timeout in steps:
        try:
            result = _run(name, cmd, timeout)
        except subprocess.TimeoutExpired as exc:
            result = StepResult(name, 124, timeout, f"Timed out after {timeout}s\n{exc}")
        _print_result(result)
        results.append(result)

    failed = [r for r in results if not r.ok]
    print("\nSUMMARY")
    print(f"Passed: {len(results) - len(failed)}/{len(results)}")
    if failed:
        print("Failed steps: " + ", ".join(r.name for r in failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
