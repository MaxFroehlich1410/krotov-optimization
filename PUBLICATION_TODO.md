# Publication Repository Checklist

This checklist records the publication cleanup status for the Hybrid Krotov
paper repository.

## Reproducibility Scope

- [x] Keep only the code needed to reproduce the two paper experiments:
  leakage-safe four-bit parity and Perez-Salinas `crown`.
- [x] Add a top-level reproducibility README with commands for running shards,
  native parity L-BFGS, parity merging, Perez-Salinas shards, and plot
  regeneration.
- [x] Document that users regenerate paper plots by rerunning the sweeps from
  scratch; raw sweep archives are intentionally not published.
- [x] Ensure final benchmark runners use the same default three seeds:
  `0 1 2`.

## Paper Artifacts

- [x] Remove manuscript LaTeX source and build artifacts.
- [x] Remove paper PDFs and earlier-draft PDFs.
- [x] Keep only the two final plot PDFs used in the paper:
  `paper_figures/parity_loss_vs_iteration_log.pdf` and
  `paper_figures/perez_salinas_loss_vs_iteration_log.pdf`.
- [x] Remove old non-log plot PDFs from the former paper folder.

## Dependency Cleanup

- [x] Remove the tracked `vendor/` directory.
- [x] Replace vendored PennyLane usage with pinned dependencies in
  `requirements.txt`.
- [x] Remove vendored PennyLane path insertion from experiment scripts.
- [x] Pin dependency versions tightly enough for figure reproduction.

## Repository Structure

- [x] Remove unrelated experiments from this publication branch.
- [x] Keep the required experiment folders:
  `experiments/parity_optimizer_sweeps/` and
  `experiments/two_moons_perez_salinas_optimizer_sweeps/`.
- [x] Keep plotting and merge scripts with the corresponding experiment source.
- [x] Update `.gitignore` so generated results are ignored while allowing the
  curated paper plot PDFs.

## Generated Files

- [x] Remove Python bytecode and cache directories.
- [x] Remove macOS metadata.
- [x] Remove local matplotlib cache files.
- [x] Remove old tracked generated experiment outputs that are not part of the
  final paper reproducibility package.

## Documentation Checks

- [x] Update the root `README.md` to describe the paper experiments, expected
  runtime, output files, and retained paper figures.
- [x] Remove stale references to old paper locations.
- [x] Document that QNG is excluded from the final Perez-Salinas sweep and why.
- [x] Document that Rotosolve is included for parity but omitted for
  Perez-Salinas because exact frequency metadata is not reliable for the
  sample-dependent re-uploading objective.

## Validation

- [x] Run syntax checks over all retained Python modules.
- [x] Run help checks for both experiment runners and the Perez-Salinas plotting
  script.
- [x] Run lightweight native smoke tests for parity Hybrid Krotov and
  Perez-Salinas native L-BFGS.
- [x] Confirm the working tree contains no LaTeX artifacts and only the two
  allowed paper plot PDFs.
- [x] Confirm generated caches are removed after validation.
