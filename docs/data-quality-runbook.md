# Data-quality runbook

This note explains how to audit and prepare dissertation data without relying
on an AI assistant to make the substantive decision.

## Start with evidence

Read `HANDOFF.md` and the relevant audit script. Record the raw file name,
download date, source, row count, and the question you are answering. Keep the
raw extract unchanged.

When duplicates appear, first separate exact full-row copies from records that
only share an apparent key. Compare every source column, count the affected
dates and groups, and inspect whether the dates align with daylight saving or a
known source event. A repeated local timestamp is not automatically a
duplicate.

## Make the smallest defensible derived-data change

Use a deterministic rule that another person can repeat. For example, remove
only byte-for-byte identical rows from a derived table. Retain different rows
from the repeated October local hour unless the source gives enough information
to reconstruct a unique time-zone-aware timestamp.

Record the input rows, removed rows, retained repeated-time rows, output rows,
and date range. Do not retrain a model as part of this check.

## Constraint-flow commands

From the repository root:

```powershell
.\venv\Scripts\python.exe src\36_audit_neso_constraint_flows.py
.\venv\Scripts\python.exe src\37_build_neso_constraint_features.py
Import-Csv results\36_neso_constraint_flow_audit.csv
Import-Csv results\37_neso_constraint_feature_audit.csv
```

The September 2026 refresh removed 1,392 exact full-row copies in derived
features and retained 88 records at 44 repeated local-time keys from the two
October clock-change days. This is appropriate for daily aggregation. Any
future intraday analysis needs a separate validated timestamp design.

## Your decision checklist

Before accepting the result, ask:

1. Can I explain the rule in one sentence in the report?
2. Would another researcher get the same output from the same raw file?
3. Does the source prove the interpretation, or is this a limitation to state?
4. Does the change enter an evaluation period whose results I will cite?

If the last answer is yes, decide explicitly whether a model rerun is needed.
