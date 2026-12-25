# Overview

See [ARCHITECTURE.md](ARCHITECTURE.md).


# Installation

The following section explains how to install the deal.ii finite element library for macOS, Ubuntu and Windows.
After completing these instructions, the [CMake](#cmake) section explains how to build the `gpe` programs.


## macOS

Download the latest deal.ii `.dmg` from GitHub:

https://github.com/dealii/dealii/releases

Either download the Sequoia (macOS 15.x) or Tahoe (macOS 26.x) version. Install the file
like any other macOS application, by dragging it to `Applications`. 

> *Note:*
> The latest available version for Intel CPUs is version 9.5.2.

Depending on security settings, you may need to approve the `.dmg` manually. See the 
[Mac User Guide](https://support.apple.com/de-de/guide/mac-help/mh40616/mac)
for details.

Opening the deal.ii application results in a terminal with a correctly set environment for building deal.ii programs.
If not done before, ensure `XCode` is installed:

```bash
xcode-select --install
```

For more information, see the [deal.ii Wiki](https://github.com/dealii/dealii/wiki/MacOSX).


## Ubuntu

Install the deal.ii packages:

```bash
sudo apt install libdeal.ii-dev libdeal.ii-doc
```

This installs both the library files, and the deal.ii examples.

Depending on the Ubuntu version, these packages may be out-of-date. A 
[personal package archive](https://launchpad.net/~ginggs/+archive/ubuntu/deal.ii-9.7.1-backports) 
for 9.7.1 is available.

After installation, all libraries are available in the system path.

For more information, see the [deal.ii Wiki](https://github.com/dealii/dealii/wiki/Debian-and-Ubuntu).


## Windows

Install [WSL](https://learn.microsoft.com/en-us/windows/wsl/install) and follow the instructions for [Ubuntu](#ubuntu).


# CMake

After installing `deal.ii`, the project can be built with `CMake`. Download the git repository and initialize the submodules:

```bash
git clone --recurse-submodules https://github.com/Riemannian-Multilevel/gpe-multilevel-dealii
cd gpe-multilevel-dealii
```

Navigate to the source directory and build the applications:

```bash
rm -rf build
mkdir build
cd build

cmake -DCMAKE_BUILD_TYPE=Release ..
make -j
```

> *Note:*
> The *Release* and *Debug* build types are optimized for performance and debugging, respectively.

After the process is completed, all `gpe` programs are available in the `build` directory. 


# Usage

Each program has command-line parameters that can be listed with the `--help` flag. For example:

```bash
./main_coarse --help
Allowed options:
  --help                                produce help message

General problem options:
  --degree arg (=1)                     polynomial degree for finite element
  --dimension arg (=2)                  problem dimension
  --order arg (=default)                ordering for degrees of freedom
                                        (default|random|cuthill_mckee|king|min_
                                        deg)
  --boundary arg (=neumann)             boundary constraints
                                        (neumann|dirichlet)
  --radius arg (=10)                    default radius of the cube domain
  --beta arg (=100)                     non-linearity factor
  --mesh arg (=quadrilateral)           type of mesh elements used
                                        (quadrilateral|simplex)
  --potential arg (=square)             used potential (zero|constant|square|op
                                        tical_lattice|expression)
  --potential-expr arg                  potential as an expression in the
                                        coordinates x[,y[,z]] (e.g.
                                        "0.5*(x^2+y^2)"); implies --potential
                                        expression
  --initial arg (=constant)             initial value (constant|cosine|random)
  --initial-arg arg                     value (constant, default 1) or bump
                                        radius (cosine, default --radius)
  --seed arg (=42)                      seed of the random number generator
  --tol-inner-a arg (=0.01)             tolerance of the solves with A,
                                        relative to the right-hand side, in (0,
                                        1) (other solves: --tol-inner)

RGD options:
  --max-iter arg (=25)                  maximum number of iterations
  --max-coarse-iter arg (=4)            maximum number of iterations on coarse
                                        levels
  --tol-residual arg (=0.0001)          tolerance for the M-norm of the
                                        residual A x - lambda M x; it scales
                                        like h^dimension: compare runs on the
                                        same mesh level only
  --tol-coarse-residual arg (=0)        absolute tolerance for the residual on
                                        coarse levels (0: off)
  --step-size arg (=1)                  step size for RGD
  --coarse-step-size arg                step size for RGD on coarse levels
                                        (default: --step-size)
  --line-search [=arg(=1)] (=0)         use armijo line search
  --coarse-line-search [=arg(=1)]       use armijo line search on coarse levels
                                        (default: --line-search)
  --ls-max-iter arg (=3)                maximum number of iterations for line
                                        search
  --ls-alpha arg (=1)                   alpha for armijo line search
  --ls-beta arg (=0.59999999999999998)  beta for armijo line search
  --ls-sigma arg (=0.20000000000000001) sigma for armijo line search
  --ls-min arg (=0.10000000000000001)   armijo line search stops after a
                                        rejected step size below this value
                                        (not reached with the default
                                        --ls-max-iter 3: 1, 0.6, 0.36)

multilevel options:
  --levels arg                          number of mesh levels: the initial mesh
                                        is refined levels - 1 times
  --multilevel arg                      consecutive levels of the hierarchy,
                                        e.g. 9,8,7

Inner solver options:
  --solver arg (=cg)                    sparse solver (gmres|minres|cg); minres
                                        with a preconditioner P measures the
                                        residual in the P^-1-norm
  --precond arg (=none)                 preconditioner (none|diagonal|sparse_il
                                        u)
  --max-inner arg (=500)                maximum number of iterations for sparse
                                        solver
  --tol-inner arg (=9.9999999999999995e-07)
                                        tolerance of the sparse solves,
                                        relative to the right-hand side, in (0,
                                        1) (Gross-Pitaevskii: the solves with
                                        M; solves with A: --tol-inner-a)

FAS options:
  --kappa arg (=0.80000000000000004)    coarse step only if |R g| >= kappa |g|,
                                        with g the gradient on the finer level
                                        and R g its restriction to the coarser
                                        level, both in the metric --metric
  --eps arg (=2e-08)                    coarse step only if |R g| >= eps, see
                                        --kappa
  --coarse-every arg (=1)               minimum number of fine steps between
                                        two coarse steps (0: coarse steps may
                                        follow each other)

Coarse model options:
  --metric arg (=mass)                  metric for coarse model
                                        (none|frobenius|mass)
  --transport arg (=mass)               vector transport operator
                                        (frobenius|mass|mass_adjoint|frobenius_
                                        adjoint|frobenius_projection);
                                        frobenius: same as frobenius_adjoint;
                                        frobenius_projection: mass with the
                                        projections in the F-metric;
                                        frobenius*: the prolongation projects
                                        in the F-metric; *_adjoint: the
                                        restriction is the adjoint of the
                                        prolongation in --metric

Output options:
  --output-bin arg                      write all iterates in binary format,
                                        optionally with base name
                                        (--output-bin=<name>)
  --output-vtk arg                      write the solution in VTK format,
                                        optionally with base name
                                        (--output-vtk=<name>)
  --output-every arg (=0)               with --output-vtk, also write every
                                        k-th and the final iterate as a series
                                        (0: final iterate only)
  --simple-table [=arg(=1)] (=0)        write the iterates of all levels as
                                        rows of one table as they are computed,
                                        without reduction rates (default: one
                                        table per level when its cycle
                                        finishes)
```

To replicate the paper results, run the study from the `build` directory:

```bash
cd build
python3 ../study.py --kappa 0.45 --iter-range 200 --plot-args='--coarse-steps --fig7-depth 5'
```

This runs three stages, which can also be run one at a time (`python3 ../study.py study|median|figures`):

- `study`: every configuration runs `--reps` times (default 3). Each study gets a new directory
  `runs/l<level>_<potential>_<date>_<time>_<commit>/` (`-dirty` is added for uncommitted changes), with the
  tables (`.org`) and messages (`.log`) of the repetitions in `rep<k>/`, the source state (`commit.txt`,
  `dirty.txt`, `dirty.patch`), the parameters and the build type (`params.txt`) and the binary used, which must
  be built from the source tree of `study.py`. `runs/latest` links to the last study. An existing directory
  is never overwritten. Every run uses one thread (`DEAL_II_NUM_THREADS=1`), since the CPU time of the tables
  is the sum over the threads; `--threads N` changes that, `--threads 0` uses all cores.
- `median`: `plot/median_tables.py` writes the tables with the median CPU time over the repetitions.
- `figures`: `plot/plot_convergence.py` writes Figures 7/8/9 of the paper for the mass and the Frobenius metric
  to `figures/b<beta>/`, for every beta. A figure whose tables are missing is skipped.

`median` and `figures` use the latest study, or another one with `--out runs/<study>`.

The parameters and their defaults are listed by `python3 ../study.py --help`. Pass the same parameters to
`median` and `figures`:

```bash
python3 ../study.py --beta-range 100 1000 10000 --iter-range 20 40 60 --top-level 10 --reps 1
python3 ../study.py figures --plot-args='--format png --coarse-steps'
```

`--beta-range` and `--iter-range` are paired and must have the same length.

This requires the Python packages `seaborn`, `pandas` and `orgparse`, and `pdflatex` for figures in PDF (the default).


# AI disclosure

Claude (Fable 5, Opus 5.5) was used for the following:

* Generation of prototypes in `staging/` and `plot/`
  * `plot/plot_*.py`: plotting code
  * `staging/test/`: numerical tests
* Code review and debugging
* Doxygen documentation

Commits, which were assisted by Claude, have their (co-)authorship set accordingly.
