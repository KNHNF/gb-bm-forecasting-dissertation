# Repository checkpoint hygiene

## What was built

The repository now ignores regenerated processed feature tables, prediction tables and synthetic parquet data. Small audit outputs, model summaries, source manifests and the scripts that recreate derived data remain visible to Git.

## Why this approach

The project needs a reviewable research record without committing large derived files that can be recreated from documented inputs and scripts. Compact result tables preserve the evidence behind reported findings.

## Problems hit

Two tracked result CSVs changed only through insignificant floating-point representation after regeneration. They create review noise without changing any finding.

## Outcome

The pending checkpoint separates reproducible source code and evidence from regenerated data. It is ready for focused review before any commit.
