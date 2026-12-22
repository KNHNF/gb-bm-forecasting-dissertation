# Intraday candidate-source gate

Each candidate must have historic retention, a publication or revision
timestamp, sufficient coverage and a deterministic feature rule using only
information available before the stated lead time.

The first audit covers bid-offer data, indicated forecast evolution and system
warnings. All three are rejected for the first retrospective two-hour model:

- bid-offer records lack a historic submission or revision timestamp;
- indicated forecast evolution returned no retained historic sample;
- system warnings have a publication timestamp but no structured delivery
  interval, only warning type and free text.

System warnings remain useful manual case-study context. Bid-offer and
physical-notification data can be captured prospectively, but cannot become
retrospective model features unless a distinct historic-vintage route is
documented.
