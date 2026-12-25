#!/usr/bin/env python3
"""Runs the study and evaluates it. From the build directory:

    python3 ../study.py             all stages: a new study, its median tables and figures
    python3 ../study.py study       a new study only
    python3 ../study.py median      median tables of the latest study (or of --out runs/<study>)
    python3 ../study.py figures     median tables and figures of the latest study (or of --out runs/<study>)
    python3 ../study.py -n [stage]  prints the commands of the stage only: runs nothing and writes no files

  study    REPS repetitions of all runs in OUT/rep<k>/ (tables in .org, messages in .log files), with the
           source state (commit.txt, dirty.txt, dirty.patch), the parameters and the build type (params.txt)
           and the binary used (main_coarse), which must be built from this source tree. Every study gets a
           new directory runs/l<level>_<potential>_<date>_<time>_<commit>, with -dirty after the commit if
           tracked files have uncommitted changes; runs/latest links to the last one. Every run uses
           --threads threads (default 1).
  median   plot/median_tables.py: tables with the median CPU time over the repetitions in OUT/
  figures  plot/plot_convergence.py: Figures 7-9 per beta and metric in OUT/figures/b<beta>/; a figure
           without its tables is skipped
           plot/plot_times_table.py: CPU time table per beta and transport in
           OUT/figures/b<beta>/times_<transport>.tex (time to reach --tol-res)

Parameters are options, e.g.
    python3 ../study.py --beta-range 100 1000 10000 --iter-range 20 40 60 --top-level 10 --reps 1
    python3 ../study.py figures --plot-args='--format png --coarse-steps'
Pass the same parameters to median and figures.
"""
import argparse
import contextlib
import datetime
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent  # the source tree

# --transport per transport token and metric token of the file names.
# proj, Version IV: the prolongation and the restriction project orthogonally in the metric of the token.
# adj, Version III: the prolongation projects M-orthogonally for both metrics ("mass" in mass_adjoint). The restriction
# is its adjoint in --metric: in the M-metric for mass, in the Euclidean metric for frob.
TRANSPORTS = {"proj": {"mass": "mass", "frob": "frobenius_projection"},
              "adj": {"mass": "mass_adjoint", "frob": "mass_adjoint"}}
METRICS = {"mass": "mass", "frob": "frobenius"}

DRY_RUN = False  # --dry-run: run() prints the commands without running them


def fail(message):
    sys.exit(f"error: {message}")


def run(argv, stdout=None, env=None):
    """Prints the command like `set -x`, runs it and stops the study if it fails. stdout: file for the output;
    the messages (stderr) go to the same name ending in .log. env: environment variables set for the command,
    printed in front of it. With --dry-run only prints the command."""
    argv = [str(a) for a in argv]
    env = env or {}
    assignments = "".join(f"{name}={shlex.quote(value)} " for name, value in env.items())
    log = stdout.with_suffix(".log") if stdout else None
    redirect = f" > {shlex.quote(str(stdout))} 2> {shlex.quote(str(log))}" if stdout else ""
    print("+", assignments + shlex.join(argv) + redirect, flush=True)
    if DRY_RUN:
        return
    with (open(stdout, "w") if stdout else contextlib.nullcontext()) as f, \
         (open(log, "w") if log else contextlib.nullcontext()) as g:
        if subprocess.run(argv, stdout=f, stderr=g, env={**os.environ, **env}).returncode != 0:
            fail(f"{shlex.join(argv)} failed" + (f", see {log}" if log else ""))


def git(*args):
    """Output of a git command in the source tree ("" if it fails)."""
    return subprocess.run(["git", "-C", SRC, *args], capture_output=True, text=True).stdout


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", nargs="?", choices=["all", "study", "median", "figures"], default="all")
    p.add_argument("-n", "--dry-run", action="store_true", help="print the commands only; writes no files")
    p.add_argument("--out", type=Path, help="study directory; default: a new one for all/study, else runs/latest")
    p.add_argument("--argv0", default="./main_coarse")
    p.add_argument("--reps", default=3, type=int, help="repetitions of every run")
    p.add_argument("--threads", default=1, type=int,
                   help="threads of every run (DEAL_II_NUM_THREADS); 0: all cores. The CPU time is the sum over "
                        "the threads (default: 1)")
    p.add_argument("--beta-range", nargs="+", default=["1000"])
    p.add_argument("--iter-range", nargs="+", default=["150"], help="--max-iter of the multilevel runs, one per beta")
    p.add_argument("--metrics", nargs="+", choices=METRICS, default=["mass", "frob"])
    p.add_argument("--transports", nargs="+", choices=TRANSPORTS, default=["proj", "adj"])
    p.add_argument("--depths", nargs="+", default=[2, 3, 4, 5], type=int, help="numbers of levels")
    p.add_argument("--kappa", default="0.5")
    p.add_argument("--eps", default="2e-8")
    p.add_argument("--tol-res", default="1e-8")
    p.add_argument("--top-level", default=11, type=int, help="finest level")
    p.add_argument("--radius", default="11")
    p.add_argument("--boundary", default="dirichlet")
    p.add_argument("--potential", default="optical_lattice", help="also the ending of the file names")
    p.add_argument("--line-search", default=1, type=int, choices=[0, 1])
    p.add_argument("--coarse-line-search", type=int, choices=[0, 1], help="default: as --line-search")
    p.add_argument("--max-coarse-iter", default="4", help="--max-coarse-iter of the multilevel runs")
    p.add_argument("--tol-coarse-residual", default="0")
    p.add_argument("--simple-table", default=1, type=int, choices=[0, 1])
    p.add_argument("--plot-args", default="", help="options of plot_convergence.py, e.g. --plot-args='--format tex'")
    a = p.parse_args()

    if a.reps < 1:
        p.error("--reps must be a positive integer")
    if a.threads < 0:
        p.error("--threads must be 0 (all cores) or a positive integer")
    if len(a.beta_range) != len(a.iter_range):
        p.error("--beta-range and --iter-range differ in length")
    return a


def study_dir(a):
    """A new directory runs/l<level>_<potential>_<date>_<time>_<commit>[-dirty]."""
    commit = git("rev-parse", "--short", "HEAD").strip()
    if git("status", "--porcelain", "--untracked-files=no"):
        commit += "-dirty"
    now = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return Path(f"runs/l{a.top_level}_{a.potential}_{now}_{commit}")


def cache_entry(a, name):
    """Value of a variable in the CMakeCache.txt of the build tree of --argv0."""
    for line in (Path(a.argv0).parent / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(f"{name}:"):
            return line.partition("=")[2]


def record_source(a, out):
    """The parameters, the build type and the source state of the study. dirty.patch holds the changes of tracked
    files only; untracked files are listed in dirty.txt."""
    with open(out / "params.txt", "w") as f:
        for name, value in vars(a).items():
            if isinstance(value, list):
                value = " ".join(map(str, value))
            print(f"{name}={value}", file=f)
        print(f"build_type={cache_entry(a, 'CMAKE_BUILD_TYPE')}", file=f)
    (out / "commit.txt").write_text(git("rev-parse", "HEAD"))
    (out / "dirty.txt").write_text(git("status", "--short"))
    (out / "dirty.patch").write_text(git("diff", "HEAD"))


def runs(a, binary):
    """The runs of one repetition, in the order of the study: (file name, command)."""
    common = [binary, "--potential", a.potential, "--boundary", a.boundary, "--radius", a.radius]
    if a.line_search:
        common.append("--line-search")
    if a.simple_table:
        common.append("--simple-table")
    coarse = ["--max-coarse-iter", a.max_coarse_iter, "--tol-coarse-residual", a.tol_coarse_residual]
    if a.coarse_line_search is not None:
        coarse += ["--coarse-line-search", a.coarse_line_search]
    L = a.top_level

    for beta, iters in zip(a.beta_range, a.iter_range):
        # Single level reference, solved to a residual of 1e-14
        yield (f"sl_b{beta}_l{L}_{a.potential}.org",
               common + ["--levels", L, "--metric", "none", "--max-iter", 1000, "--tol-residual", "1e-14",
                         "--beta", beta])

        # Multilevel
        for depth in a.depths:
            levels = ",".join(str(level) for level in range(L, L - depth, -1))  # e.g. 11,10,9 for depth 3
            for metric in a.metrics:
                for transport in a.transports:
                    yield (f"ml_{metric}_{transport}_b{beta}_l{L}_depth{depth}_{a.potential}.org",
                           common + coarse + ["--kappa", a.kappa, "--eps", a.eps, "--multilevel", levels,
                                     "--max-iter", iters, "--tol-residual", a.tol_res, "--beta", beta,
                                     "--metric", METRICS[metric], "--transport", TRANSPORTS[transport][metric]])


def link_latest(out):
    latest = Path("runs/latest")
    latest.parent.mkdir(exist_ok=True)
    latest.unlink(missing_ok=True)
    latest.symlink_to(out.resolve())


def study(a, out):
    """REPS repetitions of all runs, in the new directory out (out/rep<k>/)."""
    if out.exists():
        fail(f"{out} exists: choose another --out")

    # Build the binary first, so that the recorded source state describes it
    run(["cmake", "--build", Path(a.argv0).parent, "--target", "main_coarse"])

    # The runs use a copy of the binary: rebuilding main_coarse during the study does not affect them
    binary = out / "main_coarse"
    if not DRY_RUN:
        source = cache_entry(a, "CMAKE_HOME_DIRECTORY")
        if Path(source).resolve() != SRC:
            fail(f"{a.argv0} is built from {source}, not from {SRC}: run the study.py of that source tree")
        out.mkdir(parents=True)
        record_source(a, out)
        shutil.copy2(a.argv0, binary)

    # deal.II takes the number of threads from DEAL_II_NUM_THREADS and uses all cores without it
    os.environ.pop("DEAL_II_NUM_THREADS", None)
    env = {"DEAL_II_NUM_THREADS": str(a.threads)} if a.threads > 0 else {}

    total = a.reps * len(list(runs(a, binary)))
    count = 0
    for rep in range(1, a.reps + 1):
        rep_dir = out / f"rep{rep}"
        if not DRY_RUN:
            rep_dir.mkdir()
        for name, argv in runs(a, binary):
            count += 1
            print(f"[{count}/{total}]", flush=True)
            run(argv, stdout=rep_dir / name, env=env)

    if DRY_RUN:
        return
    # Marks the study as complete for median and figures
    (out / "study.done").touch()
    link_latest(out)


def median(a, out, new_study):
    if DRY_RUN and new_study:  # the dry run of the study made no rep directories
        reps = [out / f"rep{rep}" for rep in range(1, a.reps + 1)]
    elif not (out / "study.done").exists():
        fail(f"no complete study in {out}: run {sys.argv[0]} study")
    else:
        reps = sorted(out.glob("rep*"))
    run(["python3", SRC / "plot/median_tables.py", out, *reps])


def figures(a, out):
    operator = "adj" if "adj" in a.transports else "proj"  # transport of Figures 8 and 9
    for beta in a.beta_range:
        for metric in a.metrics:
            run(["python3", SRC / "plot/plot_convergence.py", "--data-dir", out,
                 "--out-dir", out / "figures" / f"b{beta}", "--metric", metric, "--operator", operator,
                 "--beta", beta, "--level", a.top_level, "--suffix", a.potential,
                 "--depths", ",".join(map(str, a.depths)), *shlex.split(a.plot_args)])

    # CPU time tables: the table compares the two metrics side by side
    if len(a.metrics) != 2:
        print("skipping plot_times_table.py: it needs two metrics", flush=True)
        return
    for beta in a.beta_range:
        table_dir = out / "figures" / f"b{beta}"
        if not DRY_RUN:
            table_dir.mkdir(parents=True, exist_ok=True)
        for transport in a.transports:
            run(["python3", SRC / "plot/plot_times_table.py", "--data-dir", out, "--operator", transport,
                 "--residual", a.tol_res, "--metrics", *a.metrics, "--depths", *a.depths, "--beta", beta,
                 "--level", a.top_level, "--suffix", a.potential,
                 "--label", f"tab:times_gp_b{beta}_{transport}",
                 "--out", table_dir / f"times_{transport}.tex"])


def main():
    global DRY_RUN
    a = parse_args()
    DRY_RUN = a.dry_run
    new_study = a.stage in ("all", "study")
    if a.out is None:
        a.out = study_dir(a) if new_study else Path("runs/latest")
    out = a.out

    if new_study:
        study(a, out)
    if a.stage in ("all", "median", "figures"):
        median(a, out, new_study)  # figures need the median tables
    if a.stage in ("all", "figures"):
        figures(a, out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("interrupted")
