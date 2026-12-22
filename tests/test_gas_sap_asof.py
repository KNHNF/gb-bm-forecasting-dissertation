import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("gas", ROOT / "src" / "206_fetch_gas_sap.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

NG = pd.DataFrame({
    "Applicable At": ["02/07/2025 12:40:00", "03/07/2025 12:40:00", "03/07/2025 12:40:00", "04/07/2025 12:40:00"],
    "Applicable For": ["01/07/2025", "01/07/2025", "02/07/2025", "03/07/2025"],
    "Data Item": "SAP, Actual Day", "Value": [3.0, 9.9, 4.0, 5.0]})
ONS = pd.DataFrame({"gas_day": pd.date_range("2025-06-20", "2025-06-30"), "sap_p_kwh": 2.0})


def test_first_published_and_d_minus_2():
    series = mod.combine(mod.first_published_ng(NG), ONS)
    assert series.loc[series["gas_day"] == "2025-07-01", "sap_p_kwh"].item() == 3.0   # first vintage, not the revision
    out = mod.asof_features(series, ["2025-07-03", "2025-07-04"]).set_index("delivery_date")
    assert str(out.loc["2025-07-03", "sap_latest_gas_day"].date()) == "2025-07-01"     # G=2 Jul published 12:40 on 3 Jul
    assert out.loc["2025-07-04", "sap_latest_p_kwh"] == 4.0
    assert out.loc["2025-07-04", "cutoff_utc"] == pd.Timestamp("2025-07-03T23:00Z")
    mod.assert_asof(out.reset_index())


def test_ons_backup_lag_gmt():
    ons = pd.DataFrame({"gas_day": pd.date_range("2021-01-01", "2021-01-20"), "sap_p_kwh": range(20)})
    series = mod.combine(mod.first_published_ng(NG), ons)
    out = mod.asof_features(series, ["2021-01-15"]).iloc[0]
    assert str(out["sap_latest_gas_day"].date()) == "2021-01-08"       # 7-day cautious lag
    assert out["sap_source"].startswith("ons")
    assert out["cutoff_utc"] == pd.Timestamp("2021-01-15T00:00Z")
    mod.assert_asof(mod.asof_features(series, ["2021-01-15"]))


def test_xlsx_parser_roundtrip(tmp_path):
    import zipfile
    sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
             '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
             '<row r="2"><c r="A2"><v>43101</v></c><c r="B2"><v>1.7083</v></c></row></sheetData></worksheet>')
    wb = ('<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
          '<sheet name="System Average Price" sheetId="1" r:id="rId1"/></sheets></workbook>')
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
    sst = '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Applicable For</t></si></sst>'
    path = tmp_path / "x.xlsx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/sharedStrings.xml", sst)
    ons = mod.parse_ons(mod.read_xlsx_sheet(path.read_bytes(), "System Average Price"))
    assert len(ons) == 1 and str(ons.iloc[0]["gas_day"].date()) == "2018-01-01" and ons.iloc[0]["sap_p_kwh"] == 1.7083
