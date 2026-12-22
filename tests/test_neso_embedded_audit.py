import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("embedded", ROOT / "src" / "23_audit_neso_embedded_forecasts.py")
embedded = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(embedded)
def test_yearly_output_is_distinct():
    assert embedded.yearly_output(2019) != embedded.yearly_output(2020)