"""Synthetic-only gate tests: no restricted data or network access."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location("preflight", Path(__file__).with_name("preflight.py"))
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_missing_tables_are_not_zero_observations(self):
        result = preflight.inspect_inputs(self.root)
        self.assertEqual(len(result), 4)
        for item in result.values():
            self.assertEqual(item["status"], "MISSING")
            self.assertNotIn("raw_rows", item)

    def test_sentinel_rows_retained_numeric_inference_and_no_raw_output(self):
        (self.root / "participants_train.csv").write_text(
            "cohort,participant_id,age,gender\nA,SYNTHETIC_ONLY,30,F\nTESTSUBJECT,TESTSUBJECT,TESTSUBJECT,TESTSUBJECT\n"
        )
        item = preflight.inspect_inputs(self.root)["participants_train.csv"]
        self.assertEqual(item["status"], "AVAILABLE")
        self.assertEqual(item["raw_rows"], 2)
        self.assertEqual(item["sentinel_rows"], 1)
        self.assertEqual(item["available_participant_ids"], 1)
        self.assertEqual(item["missing_by_field"]["age"], 1)
        self.assertIn("float", item["inferred_dtypes"]["age"])
        self.assertNotIn("SYNTHETIC_ONLY", json.dumps(item))

    def test_schema_failure(self):
        (self.root / "participants_train.csv").write_text("wrong_column\n1\n")
        item = preflight.inspect_inputs(self.root)["participants_train.csv"]
        self.assertEqual(item["status"], "SCHEMA_MISMATCH")
        self.assertIn("participant_id", item["missing_required_columns"])

    def test_malformed_csv_has_no_row_contents_in_error(self):
        (self.root / "labels_train.csv").write_text('participant_id\n"RESTRICTED_SYNTHETIC')
        item = preflight.inspect_inputs(self.root)["labels_train.csv"]
        self.assertEqual(item["status"], "INVALID_CSV")
        self.assertNotIn("RESTRICTED_SYNTHETIC", json.dumps(item))

    def test_empty_input_is_not_available(self):
        (self.root / "participants_train.csv").write_text("cohort,participant_id,age,gender\n")
        self.assertEqual(preflight.inspect_inputs(self.root)["participants_train.csv"]["status"], "EMPTY_TABLE")

    def test_blocked_cli_creates_provenance_and_returns_nonzero(self):
        out = self.root / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            code = preflight.main(["--data", str(self.root), "--out", str(out)])
        self.assertEqual(code, 2)
        manifest = json.loads((out / "phase2_preflight.json").read_text())
        self.assertIsNone(manifest["dataset_revision"])
        self.assertEqual(manifest["status"], "BLOCKED")
        self.assertTrue((out / "summary.md").is_file())


if __name__ == "__main__":
    unittest.main()
