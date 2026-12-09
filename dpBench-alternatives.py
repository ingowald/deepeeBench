#!/usr/bin/env python3
"""dpBench-alternatives: compares dprt backend alternatives (the config-* files).

For every <root>/config-<name> file (each holding cmake flags), this
  1. configures, builds and installs ../deepeeRT with those flags into
     builds/<name>/deepeeRT-{build,install}, and
  2. configures and builds this project's bench tools against that install
     into builds/<name>/dpBench.
Then it runs every .dpbench file in the given dpBenchData directory with
every config's bench tool - the cuBQL-double reference config first, then
the others, each with a timeout of 10x the reference's runtime - and writes the results - runtime, and whether
hits are correct to within 2 ulps at double and at float precision - to
results/alternatives-<hostname>.html (rows: benches, columns: configs), plus
the same table as LaTeX in results/alternatives-<hostname>.tex.
"""

import argparse
import datetime
import fnmatch
import html
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEEPEERT_DIR = ROOT.parent / "deepeeRT"
BUILDS_DIR = ROOT / "builds"
RESULTS_DIR = ROOT / "results"
# always run first, per bench; its runtime sets the other configs' timeout
REFERENCE_CONFIG = "cuBQL-double"
TIMEOUT_FACTOR = 10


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


def bench_command(bench_file: Path, tool: Path, watchdog: int):
    """Return the command line for running a .dpbench file with 'tool'.

    Per the dpBenchData README: '#' lines are skipped, all other lines are
    concatenated into one command line, in which {RAYSANDHITS} is the
    bench tool and {PWD} the .dpbench file's directory (commands also run
    in that directory, as some use relative paths)."""
    lines = [l for l in bench_file.read_text().splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    cmd = " ".join(lines)
    cmd = cmd.replace("{RAYSANDHITS}", shlex.quote(str(tool)))
    cmd = cmd.replace("{PWD}", shlex.quote(str(bench_file.parent)))
    return shlex.split(cmd) + ["--watchDog", str(watchdog)]


OPENMC_NOT_EMBEDDED_FLAG = "--openmc-assume-not-embedded"
OPENMC_Y0_PLANE_FLAG = "--openmc-y0-plane"


def trace_mode(bench_file: Path):
    """How dpBench traces this bench, from its command line: a
    .matsRaysAndHits rays file means dprtTrace_OpenMC() (with
    expectModelToBeProperlyEmbedded=false if the command has
    --openmc-assume-not-embedded, and an implicit y=0 plane with
    --openmc-y0-plane); anything else the regular dprtTrace().
    Returns a short label for the results tables, '' for dprtTrace()."""
    args = bench_command(bench_file, Path("dpBench"), 0)
    if not any(a.endswith(".matsRaysAndHits") for a in args):
        if OPENMC_NOT_EMBEDDED_FLAG in args:
            print(f"warning: {bench_file}: {OPENMC_NOT_EMBEDDED_FLAG} "
                  f"without a .matsRaysAndHits file", file=sys.stderr)
        return ""
    label = ("OpenMC trace, not embedded" if OPENMC_NOT_EMBEDDED_FLAG in args
             else "OpenMC trace, embedded")
    if OPENMC_Y0_PLANE_FLAG in args:
        label += ", y=0 plane"
    return label


@dataclass
class Check:
    """Gold-hit check at one precision, as reported by dpBench."""
    num_bad: int
    num_rays: int
    max_dist_ulps: float
    max_pos_ulps: float

    @property
    def ok(self):
        return self.num_bad == 0


@dataclass
class Result:
    """Outcome of running one bench with one config's bench tool."""
    status: str                     # "ok", or what went wrong
    seconds_per_pass: float = None  # time to trace all rays once
    num_rays: int = None
    checks: dict = field(default_factory=dict)  # "DOUBLE"/"FLOAT" -> Check
    log: Path = None
    wall_seconds: float = None      # runtime of the whole dpBench process
    timeout_note: str = None        # how the timeout was chosen, if it hit


def run_bench(tool: Path, bench_file: Path, log: Path, watchdog: int,
              timeout: float, timeout_note: str) -> Result:
    """Run one bench with one bench tool, killing it after 'timeout'
    seconds; parse its output."""
    if not tool.is_file():
        return Result("not built")

    try:
        cmd = bench_command(bench_file, tool, watchdog)
    except ValueError as e:
        return Result(f"bad .dpbench file: {e}")
    print("+ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        # the tool's own watchdog only covers tracing; this also covers loading
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              cwd=bench_file.parent)
        out = proc.stdout + proc.stderr
        log.write_text(out)
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        log.write_text(out + f"\n<<< TIMEOUT: killed after {timeout:.1f}s ({timeout_note}) >>>\n")
        print("  " + "#" * 60 + f"\n  ###  TIMEOUT: killed after {timeout:.1f}s ({timeout_note})"
              + "\n  " + "#" * 60, flush=True)
        return Result("TIMEOUT", log=log, wall_seconds=time.monotonic() - t0,
                      timeout_note=f"killed after {timeout:.1f} s ({timeout_note})")

    result = Result("ok", log=log, wall_seconds=time.monotonic() - t0)
    if "WATCHDOG TRIGGERED" in out:
        result.status = "watchdog"
    elif proc.returncode != 0:
        result.status = f"exit code {proc.returncode}"
    m = re.search(r"^PERF_SECONDS_PER_PASS (\S+) (\d+)", out, re.M)
    if m:
        result.seconds_per_pass, result.num_rays = float(m.group(1)), int(m.group(2))
    for m in re.finditer(r"^CHECK_(\w+) (\d+) (\d+) (\S+) (\S+)", out, re.M):
        result.checks[m.group(1)] = Check(int(m.group(2)), int(m.group(3)),
                                          float(m.group(4)), float(m.group(5)))
    if result.status == "ok" and (result.seconds_per_pass is None or not result.checks):
        result.status = "no results in output"
    print(f"  -> {result.status} ({result.wall_seconds:.1f}s)", flush=True)
    return result


def git_rev(repo: Path):
    r = subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty"],
                       capture_output=True, text=True)
    return r.stdout.strip() or "?"


def gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True)
        return ", ".join(sorted(set(r.stdout.split("\n")) - {""})) or "?"
    except FileNotFoundError:
        return "?"


def fmt_ms(seconds):
    """Milliseconds, 3 significant digits, never in exponent notation."""
    ms = seconds * 1e3
    return f"{ms:,.0f}" if ms >= 100 else f"{ms:.3g}"


def fmt_ulps(x):
    return f"{x:.3g}" if x < 1e4 else f"{x:.1e}"


def check_html(label, c: Check):
    if c.ok:
        return f'<span class="ok">{label} &#10003;</span>'
    title = (f"{c.num_bad:,} of {c.num_rays:,} rays wrong; max error: distance "
             f"{fmt_ulps(c.max_dist_ulps)} ulps, position {fmt_ulps(c.max_pos_ulps)} ulps")
    return (f'<span class="bad" title="{html.escape(title)}">{label} &#10007; '
            f'{c.num_bad:,} <small>({c.num_bad / c.num_rays:.2%})</small></span>')


def cell_html(r: Result, page_dir: Path):
    parts = []
    if r.status == "TIMEOUT":
        parts.append(f'<div class="timeout">TIMEOUT</div>'
                     f'<div class="err">{html.escape(r.timeout_note)}</div>')
    if r.seconds_per_pass is not None:
        parts.append(f'<div class="time">{fmt_ms(r.seconds_per_pass)} ms</div>')
        if r.num_rays and r.seconds_per_pass > 0:
            parts.append(f'<div class="rate">{r.num_rays / r.seconds_per_pass / 1e6:.1f} Mrays/s</div>')
    if r.checks:
        parts.append('<div class="checks">' + "<br>".join(
            check_html({"DOUBLE": "dbl", "FLOAT": "flt"}.get(k, k), r.checks[k])
            for k in ("DOUBLE", "FLOAT") if k in r.checks) + "</div>")
    if r.status not in ("ok", "TIMEOUT"):
        parts.append(f'<div class="err">{html.escape(r.status)}</div>')
    if r.wall_seconds is not None and r.status != "TIMEOUT":
        parts.append(f'<div class="wall">run: {r.wall_seconds:.1f} s</div>')
    if r.log:
        rel = os.path.relpath(r.log, page_dir)
        parts.append(f'<div class="log"><a href="{html.escape(rel)}">log</a></div>')
    return "".join(parts)


def write_html(path: Path, benches, configs, results, info, modes):
    page_dir = path.parent
    head = "".join(f"<th>{html.escape(c)}<div class='flags'>{html.escape(' '.join(f))}</div></th>"
                   for c, f in configs.items())
    rows = []
    for b in benches:
        cells = "".join(f"<td>{cell_html(results[b, c], page_dir)}</td>" for c in configs)
        mode = f"<div class='flags'>{html.escape(modes[b])}</div>" if modes[b] else ""
        rows.append(f"<tr><th class='bench'>{html.escape(b)}{mode}</th>{cells}</tr>")
    info_html = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>"
                        for k, v in info.items())
    path.write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>dpBench results: {html.escape(info["host"])}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2em; color: #222; }}
  table {{ border-collapse: collapse; }}
  th, td {{ border: 1px solid #ccc; padding: .4em .7em; vertical-align: top; }}
  table.results td {{ text-align: right; min-width: 9em; }}
  table.results th {{ background: #f4f4f4; }}
  th.bench {{ text-align: left; font-weight: 600; }}
  .flags {{ font-weight: normal; font-size: 75%; color: #666; font-family: monospace; }}
  .time {{ font-size: 110%; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .rate {{ font-size: 80%; color: #666; font-variant-numeric: tabular-nums; }}
  .checks {{ margin-top: .3em; font-size: 85%; }}
  .ok {{ color: #1a7f37; }}
  .bad {{ color: #cf222e; font-weight: 600; cursor: help; }}
  .err {{ color: #cf222e; font-size: 85%; }}
  .timeout {{ color: #fff; background: #cf222e; font-size: 160%; font-weight: 900;
              text-align: center; padding: .2em .4em; margin-bottom: .2em; letter-spacing: .05em; }}
  .wall {{ font-size: 75%; color: #888; }}
  .log {{ font-size: 75%; }}
  table.info {{ margin-bottom: 1.5em; font-size: 90%; }}
  table.info td {{ border: none; padding: .1em 1em .1em 0; }}
  p.legend {{ font-size: 85%; color: #555; max-width: 60em; }}
</style>
</head>
<body>
<h1>dpBench results: {html.escape(info["host"])}</h1>
<table class="info">{info_html}</table>
<table class="results">
<tr><th></th>{head}</tr>
{"".join(rows)}
</table>
<p class="legend">Time: one pass tracing all rays of the bench (rate: rays per second);
run: wall-clock time of the whole dpBench run, including loading.
{html.escape(REFERENCE_CONFIG)} runs first for each bench; every other config is killed with a
TIMEOUT after {TIMEOUT_FACTOR}&times; the reference's run time.
<b>dbl</b> / <b>flt</b>: every hit's distance and position are within 2 ulps of the gold hit at
double / float precision (position error: largest per-component difference, in ulps of the
largest gold position component). Hover over a failed check for details.
<b>OpenMC trace</b>: the bench uses a .matsRaysAndHits file and is traced with
dprtTrace_OpenMC() (<i>not embedded</i>: with expectModelToBeProperlyEmbedded=false;
<i>y=0 plane</i>: with dpBench's implicit y=0 plane, --openmc-y0-plane); only rays
with a valid gold hit get checked, so the ray count in its checks can be smaller.</p>
</body>
</html>
""")


LATEX_SPECIALS = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                  "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                  "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(text):
    """Escape plain text for LaTeX."""
    return "".join(LATEX_SPECIALS.get(ch, ch) for ch in str(text))


def check_latex(label, c: Check):
    if c.ok:
        return f"{label} $\\checkmark$"
    return f"{label} $\\times$ {c.num_bad:,}".replace(",", "{,}")


def cell_latex(r: Result):
    lines = []
    if r.status == "TIMEOUT":
        lines.append(r"\textbf{TIMEOUT}")
    if r.seconds_per_pass is not None:
        lines.append(fmt_ms(r.seconds_per_pass).replace(",", "{,}") + r"\,ms")
    if r.checks:
        lines.append(", ".join(check_latex({"DOUBLE": "dbl", "FLOAT": "flt"}.get(k, k), r.checks[k])
                               for k in ("DOUBLE", "FLOAT") if k in r.checks))
    if r.status not in ("ok", "TIMEOUT"):
        lines.append(r"\textit{" + tex(r.status) + "}")
    if not lines:
        return "--"
    if len(lines) == 1:
        return lines[0]
    # stacked lines in one cell, without needing extra packages
    return r"\begin{tabular}[t]{@{}r@{}}" + r" \\ ".join(lines) + r"\end{tabular}"


def write_latex(path: Path, benches, configs, results, info, modes):
    """Write the results as a LaTeX tabular, to be \\input into a table
    environment of an existing document. Needs booktabs and amssymb."""
    header = " & ".join([""] + [tex(c) for c in configs])
    def label(b):
        if not modes[b]:
            return tex(b)
        return (r"\begin{tabular}[t]{@{}l@{}}" + tex(b) + r"\\{\footnotesize "
                + tex(modes[b]) + r"}\end{tabular}")
    rows = "\n".join(" & ".join([label(b)] + [cell_latex(results[b, c]) for c in configs]) + r" \\[2pt]"
                     for b in benches)
    meta = "\n".join(f"% {k}: {v}" for k, v in info.items())
    path.write_text(f"""% dpBench-alternatives results; generated by dpBench-alternatives.py
{meta}
%
% Include into a document with \\input{{{path.name}}}, e.g. inside a table
% environment. Needs \\usepackage{{booktabs}} and \\usepackage{{amssymb}}.
%
% Time: one pass tracing all rays of the bench. dbl/flt: every hit's
% distance and position within 2 ulps of the gold hit at double/float
% precision; otherwise the number of failing rays. TIMEOUT: killed after
% {TIMEOUT_FACTOR}x the {REFERENCE_CONFIG} reference's run time. OpenMC
% trace: traced with dprtTrace_OpenMC() (not embedded: with
% expectModelToBeProperlyEmbedded=false); only rays with a valid gold hit
% get checked.
\\begin{{tabular}}{{l{"r" * len(configs)}}}
\\toprule
{header} \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
""")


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
    parser.add_argument("--benches", nargs="+", metavar="PATTERN",
                        help="only run benches whose name (e.g. bmw/persp) matches one of "
                             "these glob patterns (default: all)")
    parser.add_argument("--watchdog", type=int, default=600,
                        help="seconds after which a single bench run is aborted")
    parser.add_argument("-o", "--output", type=Path,
                        help="results page (default: results/alternatives-<hostname>.html)")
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
    if REFERENCE_CONFIG not in find_configs():
        sys.exit(f"error: reference config file 'config-{REFERENCE_CONFIG}' not found")
    # reference config always runs, and first
    configs = {REFERENCE_CONFIG: find_configs()[REFERENCE_CONFIG],
               **{c: f for c, f in configs.items() if c != REFERENCE_CONFIG}}

    bench_files = find_bench_files(data_dir)
    if not bench_files:
        sys.exit(f"error: no .dpbench files found in {data_dir}")
    benches = {str(f.relative_to(data_dir).with_suffix("")): f for f in bench_files}
    if args.benches:
        benches = {b: f for b, f in benches.items()
                   if any(fnmatch.fnmatch(b, p) for p in args.benches)}
        if not benches:
            sys.exit(f"error: no benches match {args.benches}")
    print(f"found {len(benches)} bench(es) in {data_dir}: {', '.join(benches)}")
    modes = {b: trace_mode(f) for b, f in benches.items()}

    if not args.skip_build:
        ensure_submodules(DEEPEERT_DIR)
        ensure_submodules(ROOT)

    tools = {}
    for name, flags in configs.items():
        tools[name] = BUILDS_DIR / name / "dpBench" / "dpBench"
        if not args.skip_build:
            try:
                build_config(name, flags, args.prefix_path, args.jobs)
            except subprocess.CalledProcessError as e:
                print(f"error: building config '{name}' failed: {e}", file=sys.stderr)
                tools[name] = None

    host = socket.gethostname()
    out_path = (args.output or RESULTS_DIR / f"alternatives-{host}.html").resolve()
    logs_dir = out_path.parent / f"{out_path.stem}-logs"
    results = {}
    for bench, bench_file in benches.items():
        # default timeout, used for the reference itself, and for the
        # others if the reference didn't complete
        timeout, timeout_note = 4 * args.watchdog, "default timeout"
        for name in configs:
            print(f"=== bench '{bench}', config '{name}'", flush=True)
            if tools[name] is None:
                results[bench, name] = Result("build failed")
                continue
            log = logs_dir / name / (bench.replace("/", "_") + ".log")
            r = run_bench(tools[name], bench_file, log, args.watchdog, timeout, timeout_note)
            results[bench, name] = r
            if name == REFERENCE_CONFIG and r.status == "ok":
                timeout = TIMEOUT_FACTOR * r.wall_seconds
                timeout_note = (f"{TIMEOUT_FACTOR}x {REFERENCE_CONFIG}'s "
                                f"{r.wall_seconds:.1f} s")

    info = {
        "host": host,
        "GPU": gpu_name(),
        "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "deepeeRT": git_rev(DEEPEERT_DIR),
        "deepeeBench": git_rev(ROOT),
        "data": str(data_dir),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_html(out_path, list(benches), configs, results, info, modes)
    tex_path = out_path.with_suffix(".tex")
    write_latex(tex_path, list(benches), configs, results, info, modes)
    print(f"\nwrote {out_path}\nwrote {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
