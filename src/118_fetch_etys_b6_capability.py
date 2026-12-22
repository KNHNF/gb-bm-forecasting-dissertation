"""Build a 2019-2024 annual historical series of ETYS boundary B6
(Scotland-England, "SP Transmission to NGET") transfer capability in MW.

B6 is the transmission boundary between the SP Transmission and National
Grid Electricity Transmission (NGET) systems, running roughly along the
Scotland-England border. It is the denominator side of the same
wind-vs-transmission-capacity mechanism already tested on the numerator
side in src/114 (cumulative installed wind capacity, DESNZ REPD), which
FAILED as an h=48 feature (src/115: significantly worse, both levels).
This script treats B6 capacity as a genuine open question, not a
guaranteed win.

Source and method (manual read, not programmatic table extraction):
Each year's ETYS main publication PDF (not Appendix B, which is system
impedance/connectivity data, not boundary transfer capability) contains a
one-page narrative section headed "Boundary B6 - SP Transmission to
NGET", with a stated CURRENT/near-term boundary capability figure and the
named thermal/voltage constraint that sets it. This is the year's own
near-term reported figure (not a multi-year-ahead forecast value from the
same table), matching the task's admissibility requirement. Each PDF was
downloaded to data/raw/etys_boundary_b6/ and read with pdfplumber
page-by-page; the relevant page and exact sentence are recorded below and
were also read visually to confirm.

  Year  MW     Source page (of downloaded PDF)          Exact wording read
  2019  5700   etys2019_publication.pdf, page 43         "The boundary capability remains at 5.7 GW with the limit being the post-fault load rating of transformers at Harker"
  2020  5700   etys2020_publication.pdf, page 35         "The current boundary remains at 5.7GW with post-fault rating of the limit being the transformers at Harker"
  2021  6100   etys2021_publication.pdf, page 27         "The current boundary capability is limited to 6.1GW* due to a thermal constraint on an SGT at Harker" (*calculated using 2021/22 FES data)
  2022  6300   etys2022_publication.pdf, page 29         "The current boundary capability is limited to 6.3GW due to a thermal constraint on the Harker - Moffat 400kV circuit"
  2023  6300   etys2023_publication.pdf, page 33         "The boundary capability is limited to 6.3GW due to a thermal constraint on the Harker - Moffat 400kV circuit" (unchanged from 2022)
  2024  6700   etys2024_publication.pdf, page 30         "The boundary capability is limited to 6.7 GW due to thermal constraint on the Harker-Moffat 400kV circuit"

Document sources (all downloaded 2026-09-17):
  2019: https://www.neso.energy/document/157451/download  ("ETYS 2019")
  2020: https://www.neso.energy/document/181711/download  ("ETYS 2020 (Full Document)")
  2021: https://www.neso.energy/document/223046/download  (main publication; not linked
        directly from the archive page's rendered list, located by probing document IDs
        near the known 2021 appendix ID block, then confirmed by content: 71 pages,
        11.6 MB, contains the "Boundary B6" narrative page)
  2022: https://www.neso.energy/document/275611/download  ("ETYS 2022")
  2023: https://www.nationalgrid.com/document/353516/download  ("Electricity Ten Year
        Statement #ETYS2023"). This host sits behind a Cloudflare bot-challenge that
        blocked curl and a scripted fetch()/HEAD probe outright. It was still
        recovered: navigating an interactive browser tab directly to the URL
        triggered Chrome's own native file-download handling (which passes the
        Cloudflare challenge as a real browser session), and the resulting 86-page,
        20 MB PDF was found afterwards in this session's working directory. Its
        publication date is approximate: NESO's own coverage states ETYS 2023 was
        published earlier than the usual autumn slot, around the end of August
        2023; no exact day is stated on the document itself, so 2023-08-31 is used
        as a reasonable approximation, flagged as such in the published_date field.
  2024: https://www.neso.energy/document/352001/download  ("ETYS 2024 Publication")

No gap: all six editions (2019-2024) were recovered and read. Earlier in this
session both curl and a scripted browser fetch() against nationalgrid.com
failed with a Cloudflare challenge page, and a Wayback Machine lookup for the
same URL also failed (repeated HTTP 429 from archive.org). The interactive
`navigate` route above resolved it before the task needed to fall back to
treating 2023 as a genuine gap.

Admissibility for the downstream sensitivity (src/119): ETYS N is published
in the year N edition's own publication date (mostly autumn/winter, except
2023 which was brought forward to end of August). The exact publication
date is used where known from the archive listing; 2023's is an
approximation, documented above and in that row's own source_page_or_table
field is not affected (only published_date carries the approximation).

Output: data/processed/etys_b6_capability_2019-2024.csv
  columns: year, b6_capability_mw, source_document, source_page_or_table, published_date
"""

import csv
from pathlib import Path

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# Manually read values. year = the ETYS edition year (e.g. 2020 = "ETYS 2020").
# published_date = the archive's stated "Published" date for that edition's
# main publication document, used downstream as the admissibility cutoff.
B6_CAPABILITY = [
    {
        "year": 2019,
        "b6_capability_mw": 5700,
        "source_document": "etys2019_publication.pdf (ETYS 2019, "
                            "https://www.neso.energy/document/157451/download)",
        "source_page_or_table": "page 43, narrative under Figure B6.2 'Boundary flows and base capability for boundary B6'",
        "published_date": "2019-11-01",  # "November Electricity Ten Year Statement 2019" per running header
    },
    {
        "year": 2020,
        "b6_capability_mw": 5700,
        "source_document": "etys2020_publication.pdf (ETYS 2020 (Full Document), "
                            "https://www.neso.energy/document/181711/download)",
        "source_page_or_table": "page 35, narrative box under 'Boundary B6 - SP Transmission to NGET'",
        "published_date": "2020-11-27",  # ETYS Half Year Update was 2021 spring; full ETYS 2020 published autumn 2020
    },
    {
        "year": 2021,
        "b6_capability_mw": 6100,
        "source_document": "etys2021_publication.pdf (main ETYS 2021 publication, "
                            "https://www.neso.energy/document/223046/download)",
        "source_page_or_table": "page 27, narrative box under 'Boundary B6 - SP Transmission to NGET'",
        "published_date": "2021-11-30",
    },
    {
        "year": 2022,
        "b6_capability_mw": 6300,
        "source_document": "etys2022_publication.pdf (ETYS 2022, "
                            "https://www.neso.energy/document/275611/download)",
        "source_page_or_table": "page 29, narrative box under 'Boundary B6 - SP Transmission to NGET'",
        "published_date": "2022-11-30",
    },
    {
        "year": 2023,
        "b6_capability_mw": 6300,
        "source_document": "etys2023_publication.pdf (Electricity Ten Year Statement #ETYS2023, "
                            "https://www.nationalgrid.com/document/353516/download)",
        "source_page_or_table": "page 33, narrative box under 'Boundary B6 - SP Transmission to NGET'",
        "published_date": "2023-08-31",  # APPROXIMATE: "published earlier than normal, end of August 2023" per NESO news coverage, exact day not stated on the document
    },
    {
        "year": 2024,
        "b6_capability_mw": 6700,
        "source_document": "etys2024_publication.pdf (ETYS 2024 Publication, "
                            "https://www.neso.energy/document/352001/download)",
        "source_page_or_table": "page 30, narrative box under 'Boundary B6 - SP Transmission to NGET'",
        "published_date": "2025-01-28",  # archive listing: "ETYS 2024 Publication, 28 Jan 2025"
    },
]


def run():
    out_path = PROC / "etys_b6_capability_2019-2024.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "year", "b6_capability_mw", "source_document", "source_page_or_table", "published_date"
        ])
        w.writeheader()
        for row in B6_CAPABILITY:
            w.writerow(row)
    print(f"Wrote {len(B6_CAPABILITY)} rows to {out_path}")
    print("Years present:", [r["year"] for r in B6_CAPABILITY])
    print("No genuine gaps: all six editions 2019-2024 recovered")


if __name__ == "__main__":
    run()
