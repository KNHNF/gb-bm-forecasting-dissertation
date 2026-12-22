# Physical-notification source audit

The Elexon `/balancing/physical/all` endpoint was queried for PN records for
settlement period 24 on 13 October 2026. It returned 2,727 records with
`timeFrom`, `timeTo`, `levelFrom`, `levelTo` and BMU identifiers.

`timeFrom` and `timeTo` describe intervals in the notified physical profile.
They do not state when the notification or revision was published. The
response has no publication, creation or revision timestamp.

The source therefore fails the retrospective 2-hour feature gate. A historic
response cannot show which PN version was known two hours before a settlement
period, so fitting an intraday model from it would leak later revisions.

PN remains suitable for a future prospective-only extension if snapshots are
captured at each cut-off and retained with a capture manifest. It is not an
approved retrospective model feature in this project.
