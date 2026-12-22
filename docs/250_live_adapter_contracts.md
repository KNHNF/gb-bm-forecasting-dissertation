# Live adapter contracts

The clean prospective bundle requires separate manifests for: DGWS and NDF, WINDFOR, DC four-day forecast, interconnector trades, National Gas SAP, and school holidays. Each manifest must contain delivery date, London D0 cut-off, capture time, raw payload hash, source availability time and selected values. DC uses its conservative next-day availability rule. Interconnector trades require `Published DateTime` before cut-off. SAP must be first-published National Gas value. The merge script refuses missing or duplicate features.
