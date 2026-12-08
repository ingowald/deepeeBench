#!/usr/bin/env python3
"""dpBench driver.

For every <root>/config-<name> file (each holding cmake flags), this
  1. configures, builds and installs ../deepeeRT with those flags into
     builds/<name>/deepeeRT-{build,install}, and
  2. configures and builds this project's bench tools against that install
     into builds/<name>/dpBench.
Then it finds all .dpbench files in the given dpBenchData directory.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEEPEERT_DIR = ROOT.parent / "deepeeRT"
BUILDS_DIR = ROOT / "builds"


def find_configs():
    """Return {configName: [cmake flags]} for all <root>/config-<configName> files."""
    configs = {}
    for f in sorted(ROOT.glob("config-*")):
        if f.is_file():
            configs[f.name[len("config-"):]] = shlex.split(f.read_text())
    return configs


def run(cmd, env=None):
    print("+ " + " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, env=env)


def ensure_submodules(repo: Path):
    """Check out a repo's git submodules (e.g. cuBQL, miniDP) if they aren't yet."""
    status = subprocess.run(["git", "-C", str(repo), "submodule", "status"],
                            check=True, capture_output=True, text=True).stdout
    if any(line.startswith("-") for line in status.splitlines()):
        run(["git", "-C", repo, "submodule", "update", "--init", "--recursive"])


def build_config(name, flags, prefix_path, jobs):
    """Build+install deepeeRT for this config, then build dpBench against it."""
    cfg_dir = BUILDS_DIR / name
    dprt_build = cfg_dir / "deepeeRT-build"
    dprt_install = cfg_dir / "deepeeRT-install"
    bench_build = cfg_dir / "dpBench"

    print(f"=== config '{name}': {' '.join(flags) or '(no flags)'}", flush=True)

    # local install of deepeeRT first, so it shadows any dprt in prefix_path
    env = dict(os.environ)
    env["CMAKE_PREFIX_PATH"] = os.pathsep.join(
        [str(dprt_install)] + [str(p) for p in prefix_path])

    run(["cmake", "-S", DEEPEERT_DIR, "-B", dprt_build,
         "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_INSTALL_PREFIX={dprt_install}", *flags], env)
    run(["cmake", "--build", dprt_build, "--parallel", str(jobs)], env)
    run(["cmake", "--install", dprt_build], env)

    run(["cmake", "-S", ROOT, "-B", bench_build,
         "-DCMAKE_BUILD_TYPE=Release"], env)
    run(["cmake", "--build", bench_build, "--parallel", str(jobs)], env)
    return bench_build


def find_bench_files(data_dir: Path):
    """Return all .dpbench files under data_dir (recursively), sorted."""
    return sorted(p for p in data_dir.rglob("*.dpbench") if p.is_file())


def main():
    parser = argparse.ArgumentParser(description="Run dpBench over a dpBenchData directory.")
    parser.add_argument("data_dir", type=Path,
                        help="path to the dpBenchData directory (e.g. ~/models/dpBenchData)")
    parser.add_argument("--configs", nargs="+", metavar="NAME",
                        help="only use these configs (default: all config-* files)")
    parser.add_argument("--prefix-path", nargs="*", type=Path,
                        default=[Path("~/opt").expanduser()],
                        help="extra CMAKE_PREFIX_PATH entries, e.g. for owl (default: ~/opt)")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 8,
                        help="parallel build jobs")
    parser.add_argument("--skip-build", action="store_true",
                        help="don't (re-)build deepeeRT and the bench tools")
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        sys.exit(f"error: '{data_dir}' is not a directory")
    if not DEEPEERT_DIR.is_dir():
        sys.exit(f"error: deepeeRT not found at '{DEEPEERT_DIR}' "
                 "(expected as sibling of this project)")

    configs = find_configs()
    if args.configs:
        unknown = [c for c in args.configs if c not in configs]
        if unknown:
            sys.exit(f"error: unknown config(s) {unknown}; available: {list(configs)}")
        configs = {c: configs[c] for c in args.configs}

    if not args.skip_build:
        ensure_submodules(DEEPEERT_DIR)
        ensure_submodules(ROOT)

    bench_dirs = {}
    for name, flags in configs.items():
        if args.skip_build:
            bench_dirs[name] = BUILDS_DIR / name / "dpBench"
        else:
            bench_dirs[name] = build_config(name, flags, args.prefix_path, args.jobs)

    print(f"\nbench tools for {len(bench_dirs)} config(s):")
    for name, d in bench_dirs.items():
        print(f"  {name:24s} {d / 'dpBench'}")

    bench_files = find_bench_files(data_dir)
    if not bench_files:
        print(f"no .dpbench files found in {data_dir}", file=sys.stderr)
        return 1

    print(f"\nfound {len(bench_files)} .dpbench file(s) in {data_dir}:")
    for f in bench_files:
        print(f"  {f.relative_to(data_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
