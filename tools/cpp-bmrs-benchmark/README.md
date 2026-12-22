# C++ BMRS aggregation benchmark

This project will compare equivalent C++ and pandas settlement-period aggregation workloads on the same release-safe GB electricity-market input. It tests whether C++ adds measurable value for a defined data-processing task rather than assuming that it does.

**Status: scaffold only.** No dissertation data has been copied, no aggregation implementation exists, and no timing result has been measured.

## What will be compared

- Identical input schema and aggregation definition.
- Equal output checks before benchmark timing.
- Repeated C++ and pandas runs on the same machine.
- Reported compiler, optimisation flags, data size, warm-up method and measured results.

## Data boundary

Only a public or synthetic fixture may be committed until the dissertation data release position is confirmed. Synthetic fixtures test equivalence only. They do not support a performance claim about production-scale data.

## Structure

- `src/`: later C++ aggregation executable.
- `tests/`: small-fixture equivalence contract.
- `docs/`: data-release and benchmark-method records.

## Next

Confirm the release-safe input, finish C++ basics cold, then implement both equivalent aggregation paths before measuring either.
