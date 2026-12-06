# TODO

## Planned

- State pattern for the oracles (`IterationBase`, `gpe/iteration.h`): no misplaced or missing `update()` calls.
- Types for tangent vectors and gradients.
- Python interface.
- Gradient verification inside the library.

## Solver

- **Preconditioned solves with A.** The solves with A(x) run CG without a preconditioner (`--precond none`), with
  a condition number of order h^-2. The level hierarchy and the grid transfers exist: a geometric multigrid
  V-cycle as preconditioner (or AMG) would give iteration counts independent of the mesh.
- **Smoother and coarse solver.** Gradient steps with backtracking could use Barzilai-Borwein step sizes, or
  Riemannian CG / L-BFGS. The coarsest level is solved with at most `--max-coarse-iter` gradient steps.
- **Line search with the differential.** The line search uses `metric().inner(grad, d)`; with
  `OracleBase::differential()` it can use `differential^T d`, without the metric.
- **Nested iteration.** Start the finest level from the prolonged solution of the coarser levels (as `main_bench`
  does) in `main_coarse`.
- **Cheaper coarse condition.** Each coarse check solves with M_h (fine gradient) and M_H (restriction). A lumped
  mass matrix for the condition norms would remove both solves (see `feat/mass-lumping`).
- **Matrix-free operators** (deal.II `MatrixFree`) for A and M, also as the basis of a multigrid preconditioner.

## Code

- **Coarse oracles.** Given `Gw`, the gradients of the coarse model do not depend on the metric of the model:
  `MassCoarseOracleEnergyAdaptive` and `FrobeniusCoarseOracleEnergyAdaptive` compute the same vector. Name the
  coarse oracles by the metric of their gradient, as the level oracles: `CoarseMassOracle` (M),
  `CoarseFrobeniusOracle` (F), `CoarseEnergyOracle` (energy-adaptive, replaces both `*EnergyAdaptive` classes).
- **Adjoint transports.** `AdjointTransport` with K = G reproduces `AdjointRestrictionTransport`,
  `AdjointDifferentialTransport`, `FrobeniusAdjointDifferentialTransport` and `FrobeniusProjectionTransport`,
  which it could replace.
- **Tolerance routing.** No test checks that `--tol-inner` reaches the solver with M and `--tol-inner-a` the one
  with A: build the functionals with one factory, and test with tolerances far apart (e.g. 1e-1 and 1e-10)
  that the solves with M take few and the solves with A many iterations (`PreconditionInverse::n_steps()`).
- **main_bench** scales `tol_inner` per refinement, but its `EnergyOracle` solves only with A (`tol_inner_A`).
- **A second problem** on the generic `ropt` layer (e.g. the binary continuous cuts problem of the paper), to
  check that the interfaces do not depend on the Gross-Pitaevskii problem.

## Benchmarks

- Set and record `DEAL_II_NUM_THREADS` in `study.py`: with several threads, the CPU time is summed over threads.
- A test that runs `study.py` on a tiny problem through all stages (it would have caught the column order
  breaking `median_tables.py`).
