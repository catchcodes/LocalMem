#!/usr/bin/env python3
"""Training-launcher dry-run validator.

Runs a training launcher with a stubbed `ray` executable so no cluster, GPU, or
model is ever touched, captures the exact argv the launcher would submit, and
then:

  1. validates every flag against the real Slime + Megatron argument parsers,
  2. reports every local file/directory path the launcher references that does
     not exist.

Requires a Megatron-LM checkout (set MEGATRON_DIR, or pass --megatron-dir).

Usage:
    python tools/validate_training_launcher.py training/localmem_sft.sh
    python tools/validate_training_launcher.py --all
    python tools/validate_training_launcher.py --all --megatron-dir /path/to/Megatron-LM
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MODULE_PATH_FLAGS = {
    "--custom-rm-path",
    "--custom-generate-function-path",
    "--rollout-function-path",
    "--custom-reward-post-process-path",
    "--custom-megatron-before-log-prob-hook-path",
    "--custom-megatron-before-train-step-hook-path",
    "--custom-config-path",
}
FILE_PATH_FLAGS = {
    "--hf-checkpoint",
    "--ref-load",
    "--save",
    "--load",
    "--prompt-data",
    "--eval-prompt-data",
    "--build-token-file",
    "--data-path",
}


def build_stub_ray(bindir: Path) -> Path:
    """A `ray` that records its argv NUL-separated and exits 0."""
    stub = bindir / "ray"
    stub.write_text(
        "#!/bin/bash\n"
        'printf \'%s\\0\' "$@" >> "${RAY_STUB_LOG}"\n'
        'printf \'\\0\\0\' >> "${RAY_STUB_LOG}"\n'
        "exit 0\n"
    )
    stub.chmod(0o755)
    return stub


def run_launcher(script: str, megatron_dir: str, gpus: str) -> tuple[int, str, list[list[str]]]:
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        bindir = tmpdir / "bin"
        bindir.mkdir()
        build_stub_ray(bindir)
        log = tmpdir / "ray_args.log"
        log.write_text("")

        env = dict(os.environ)
        env["PATH"] = f"{bindir}:{env['PATH']}"
        env["RAY_STUB_LOG"] = str(log)
        env["MEGATRON_DIR"] = megatron_dir
        env["LOCALMEM_TRAINING_GPUS"] = gpus
        env["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES", "0")
        # Keep readiness gates short so a dry run without live services does
        # not hang for the production default (3600s).
        env.setdefault("LOCALMEM_GRPO_WAIT_TIMEOUT", "20")
        env.setdefault("LOCALMEM_OPD_WAIT_TIMEOUT", "20")
        env.setdefault("LOCALMEM_AUTOSTART_SERVICES", "0")

        proc = subprocess.run(
            ["bash", str(REPO / script)],
            cwd=str(REPO),
            env=env,
            capture_output=True,
            text=True,
            timeout=1200,
        )

        calls: list[list[str]] = []
        current: list[str] = []
        for token in log.read_text().split("\x00"):
            if token == "":
                if current:
                    calls.append(current)
                    current = []
                continue
            current.append(token)
        if current:
            calls.append(current)

        return proc.returncode, proc.stdout + proc.stderr, calls


def extract_runtime_env(calls: list[list[str]]) -> dict[str, str]:
    """Pull the Ray job's `--runtime-env-json` env_vars.

    The launchers set CUDA_DEVICE_MAX_CONNECTIONS / NCCL_NVLS_ENABLE /
    PYTORCH_CUDA_ALLOC_CONF there; Ray injects them into the driver process.
    A faithful re-parse has to do the same, otherwise Megatron's
    parallelism assertions fail for reasons that never occur in production.
    """
    import json

    for tokens in calls:
        for i, token in enumerate(tokens):
            if token.startswith("--runtime-env-json="):
                raw = token.split("=", 1)[1]
            elif token == "--runtime-env-json" and i + 1 < len(tokens):
                raw = tokens[i + 1]
            else:
                continue
            try:
                return dict(json.loads(raw).get("env_vars", {}))
            except Exception:
                return {}
    return {}


def extract_submitted_argv(calls: list[list[str]]) -> list[str]:
    for tokens in calls:
        if "python3" in tokens:
            idx = tokens.index("python3")
            return tokens[idx + 2 :]  # skip "python3 <entrypoint>"
    return []


REAL_PARSE_SNIPPET = r"""
import json, sys
try:
    from slime.utils.arguments import parse_args
    parse_args()
    print("PARSE_OK")
except SystemExit as exc:
    print("PARSE_SYSTEMEXIT", exc.code)
except Exception as exc:
    print("PARSE_EXCEPTION", type(exc).__name__, str(exc)[:400])
"""


def real_parse(argv: list[str], megatron_dir: str, runtime_env: dict[str, str], timeout: int = 900) -> tuple[str, str]:
    """Run the genuine slime parse_args on the captured argv.

    ``slime/train.py`` calls ``parse_args()`` against ``sys.argv``; this does
    exactly the same thing in a subprocess so a bad flag or an invalid
    combination surfaces as it would in production. Environment variables from
    the Ray runtime-env are applied first, matching Ray's driver behaviour.
    """
    env = dict(os.environ)
    env.update({k: str(v) for k, v in runtime_env.items()})
    for p in (str(REPO), str(REPO / "slime"), megatron_dir):
        env["PYTHONPATH"] = f"{p}:{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else p

    proc = subprocess.run(
        [sys.executable, "-c", REAL_PARSE_SNIPPET, *argv],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    combined = proc.stdout + proc.stderr
    status = "PARSE_UNKNOWN"
    for line in combined.splitlines():
        if line.startswith("PARSE_"):
            status = line.strip()
    return status, combined


def known_flags(megatron_dir: str) -> set[str]:
    """All flags registered by Megatron-LM + Slime, mirroring what
    ``megatron.training.arguments.parse_args`` (used by ``slime/train.py``)
    registers at startup."""
    for p in (str(REPO / "slime"), str(REPO), megatron_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import argparse as ap

    from megatron.training.arguments import add_megatron_arguments
    from slime.utils.arguments import get_slime_extra_args_provider, _pre_parse_mode  # noqa: F401

    parser = ap.ArgumentParser(add_help=False, allow_abbrev=False)
    parser = add_megatron_arguments(parser)
    parser = get_slime_extra_args_provider(None)(parser)

    # Parse-flow control flags, registered by _pre_parse_mode() on its own
    # throwaway parser and merged into the namespace afterwards.
    for flag in (
        "--train-backend",
        "--debug-rollout-only",
        "--debug-train-only",
        "--load-debug-rollout-data",
    ):
        parser.add_argument(flag, nargs="?", const=True, default=None)

    # SGLang backend flags (best effort; needs sglang installed).
    try:
        from slime.backends.sglang_utils.arguments import add_sglang_arguments

        parser = add_sglang_arguments(parser)
    except Exception:
        pass

    return {o for a in parser._actions for o in a.option_strings if o.startswith("--")}


def validate(script: str, megatron_dir: str, gpus: str) -> bool:
    print("=" * 78)
    print(f"launcher: {script}")
    print("=" * 78)

    rc, output, calls = run_launcher(script, megatron_dir, gpus)
    for ln in [ln for ln in output.splitlines() if ln.strip()][-4:]:
        print(f"  | {ln}")

    argv = extract_submitted_argv(calls)
    if not argv:
        print(f"\nRESULT: launcher exited {rc} BEFORE submitting a train job.")
        print("        (no `ray job submit` call was captured; see messages above)")
        return False

    print(f"\ncaptured {len(argv)} argv tokens from `ray job submit`")

    # 1. Flag validation against the real slime+slime-plugin parser.
    try:
        known = known_flags(megatron_dir)
        unknown = []
        for token in argv:
            if token.startswith("--"):
                name = token.split("=", 1)[0]
                if name not in known:
                    unknown.append(name)
        print(f"flags known to the slime parser: {len(known)}")
        if unknown:
            print(f"\nflags NOT registered by slime/megatron ({len(unknown)}):")
            for name in unknown:
                print(f"    {name}")
        else:
            print("all submitted flags are registered")
    except Exception as exc:
        print(f"flag probe unavailable ({type(exc).__name__}: {exc}); skipping flag check")
        unknown = []

    # 2. Real parse: exactly what slime/train.py does at startup, with the
    #    Ray runtime-env applied as Ray would.
    runtime_env = extract_runtime_env(calls)
    if runtime_env:
        print(f"\nreplaying Ray runtime-env keys: {sorted(runtime_env)}")
    print("\nre-running the real `parse_args()` on the captured argv ...")
    try:
        status, combined = real_parse(argv, megatron_dir, runtime_env)
    except subprocess.TimeoutExpired:
        status, combined = "PARSE_TIMEOUT", "parse_args() did not finish in time"

    if status == "PARSE_OK":
        print("    parse_args() accepted the full argv")
    else:
        print(f"    {status}")
        interesting = [
            ln
            for ln in combined.splitlines()
            if ln.strip() and not ln.startswith("PARSE_") and "Warning" not in ln and "warn" not in ln.lower()
        ][-12:]
        for ln in interesting:
            print(f"      | {ln}")

    # 3. Path validation.
    missing = []
    for i, token in enumerate(argv):
        if token in MODULE_PATH_FLAGS:
            continue
        if token in FILE_PATH_FLAGS and i + 1 < len(argv):
            value = argv[i + 1]
            if value.startswith(("slime.", "slime_plugins.", "training.", "scripts.", "core.", "utils.")):
                continue
            p = Path(value)
            if not p.is_absolute():
                p = REPO / p
            if not p.exists():
                missing.append((token, value))
    print()
    if missing:
        print(f"missing local paths ({len(missing)}):")
        for flag, value in missing:
            print(f"    {flag} {value}")
    else:
        print("every referenced local path exists")

    ok = (status == "PARSE_OK") and not unknown and not missing
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", nargs="?", help="launcher to validate, e.g. training/localmem_sft.sh")
    parser.add_argument("--all", action="store_true", help="validate every training launcher")
    parser.add_argument("--gpus", default="8", help="GPU count to advertise (default 8)")
    parser.add_argument(
        "--megatron-dir",
        default=os.getenv("MEGATRON_DIR") or "",
        help="Megatron-LM checkout (default: $MEGATRON_DIR)",
    )
    args = parser.parse_args()

    if not args.megatron_dir or not (Path(args.megatron_dir) / "megatron").is_dir():
        parser.error(
            "a Megatron-LM checkout is required: set MEGATRON_DIR or pass "
            "--megatron-dir /path/to/Megatron-LM"
        )

    if args.all:
        scripts = [
            "training/localmem_sft.sh",
            "training/retrieval_sft.sh",
            "training/localmem_grpo.sh",
            "training/localmem_opd.sh",
        ]
    elif args.script:
        scripts = [args.script]
    else:
        parser.error("pass a launcher path or --all")

    results = {}
    for s in scripts:
        try:
            results[s] = validate(s, args.megatron_dir, args.gpus)
        except Exception as exc:  # keep going so one failure doesn't hide the rest
            print(f"\nRESULT: ERROR while validating {s}: {type(exc).__name__}: {exc}")
            results[s] = False

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for s, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {s}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
