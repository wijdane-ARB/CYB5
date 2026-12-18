"""English CLI tests on invented messages only. No classifier or network imports."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from phishfuzzer import results
from phishfuzzer import validation as v

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "benchmark_next/run_phishfuzzer_english.py"
BOOT = """
import sys, runpy
banned = {"run_common", "url_features", "llm_detector", "joblib", "torch", "transformers", "numpy", "pandas", "urllib.request"}
class RejectClassifierImport:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in banned or fullname.split(".")[0] in banned:
            raise AssertionError("forbidden import on validation path")
sys.meta_path.insert(0, RejectClassifierImport())
def audit(event, args):
    if event.startswith("socket."):
        raise AssertionError("network disallowed in validation test")
sys.addaudithook(audit)
sys.path.insert(0, str(__import__("pathlib").Path(sys.argv[1]).parent))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class EnglishValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bundle = Path(self.tmp.name)
        self.rep = {
            "representation_id": "fictional_dummy", "scope": "fictional_fixture", "common_exact_text": True,
            "paired_condition": "none", "coverage_rule": "url_required", "minimum_per_class": 1,
            "other_exclusion_rule_documented": False,
        }
        self.fixture = True
        first = "A purple moon is a metaphor. https://lunar.invalid/song"
        second = "A made-up planet turned blue yesterday. https://blue.invalid/pencil"
        self.rows = {
            "inventory": [["dummy000", "group000"], ["dummy001", "group001"], ["dummy002", "group002"]],
            "manifest": [["dummy000", "group000", "0", "independent_agreement", "1"],
                         ["dummy001", "group001", "1", "human_adjudicated", "1"]],
            "exclusions": [["dummy002", "group002", "uncertain"]],
            "payload": [self.payload("dummy000", "clean", first), self.payload("dummy001", "clean", second)],
        }

    def payload(self, key, condition, text):
        return [key, condition, self.rep["representation_id"], text, v.digest_bytes(text.encode())]

    def write(self):
        (self.bundle / "representation.json").write_text(json.dumps(self.rep), encoding="utf-8")
        inputs = {"policy": self.bundle / "representation.json"}
        for name, rows in self.rows.items():
            output = io.StringIO(newline="")
            w = csv.writer(output)
            w.writerow(v.FIELDS[name])
            w.writerows(rows)
            inputs[name] = self.bundle / f"{name}.csv"
            inputs[name].write_bytes(output.getvalue().encode())
        lock = {"track": v.TRACK, "fixture": self.fixture, "files": {
            k: v.digest_bytes(p.read_bytes()) for k, p in inputs.items()},
            "code_sha256": {k: v.digest_bytes((ROOT / k).read_bytes()) for k in v.CODE_FILES}}
        (self.bundle / "cohort-lock.json").write_text(json.dumps(lock), encoding="utf-8")

    def launch(self, *args, code=0, error=None):
        p = subprocess.run([sys.executable, "-B", "-c", BOOT, str(RUNNER), "--bundle", str(self.bundle), *args],
                           capture_output=True, text=True, timeout=20, check=False, env=os.environ.copy())
        self.assertEqual(p.returncode, code, p.stdout + p.stderr)
        self.assertNotIn("lunar.invalid", p.stdout + p.stderr)
        self.assertNotIn("dummy000", p.stdout + p.stderr)
        if error is not None:
            self.assertIn(error, p.stderr)
        return json.loads(p.stdout) if p.stdout else None

    def bad(self, error):
        self.write()
        self.launch("--validate-only", code=2, error=error)

    def test_default_validates_without_any_adapter_or_network_import(self):
        self.write()
        out = self.launch()
        self.assertTrue(out["fixture"])
        self.assertEqual(out["counts"]["included"], {"legitimate": 1, "phishing": 1})
        self.assertEqual(out["counts"]["excluded"], {"uncertain": 1})
        self.assertEqual(self.launch("--validate-only"), out)

    def test_changed_bundle_file_hash(self):
        self.write()
        with (self.bundle / "payload.csv").open("a") as f:
            f.write("changed")
        self.launch(code=2, error="cohort file digest mismatch")

    def test_changed_code_pin(self):
        self.write()
        p = self.bundle / "cohort-lock.json"
        lock = json.loads(p.read_text())
        lock["code_sha256"][v.CODE_FILES[0]] = "0" * 64
        p.write_text(json.dumps(lock))
        self.launch(code=2, error="pinned execution code mismatch")

    def test_rejects_nonbinary_label(self):
        self.rows["manifest"][0][2] = "spam"
        self.bad("non-binary")

    def test_rejects_unadjudicated_label(self):
        self.rows["manifest"][0][3] = "unreviewed"
        self.bad("unreviewed label")

    def test_rejects_duplicate_eligible_group(self):
        self.rows["inventory"][1][1] = self.rows["manifest"][1][1] = "group000"
        self.bad("duplicate in eligible cohort")

    def test_uncleared_quarantined_sibling(self):
        self.rows["inventory"][2][1] = self.rows["exclusions"][0][1] = "group000"
        self.rows["exclusions"][0][2] = "publisher_public_overlap"
        self.bad("overlap or duplicate")

    def test_candidate_partition_gap(self):
        self.rows["exclusions"] = []
        self.bad("partition has gaps")

    def test_unknown_exclusion(self):
        self.rows["exclusions"][0][2] = "after_reading_results"
        self.bad("invalid exclusion")

    def test_duplicate_group_requires_an_eligible_representative_or_quarantine(self):
        self.rows["exclusions"][0][2] = "duplicate_group"
        self.bad("no retained or quarantined group")

    def test_approved_class_minimum(self):
        self.rep["minimum_per_class"] = 2
        self.bad("class minimum")

    def test_outside_representation(self):
        self.rows["payload"][0][2] = "different_policy"
        self.bad("membership/representation mismatch")

    def test_outside_common_link_rule(self):
        self.rows["payload"][0] = self.payload("dummy000", "clean", "Purple moon, no hyperlink.")
        self.rows["manifest"][0][4] = "0"
        self.bad("common link rule")

    def test_missing_clean_payload(self):
        self.rows["payload"] = self.rows["payload"][1:]
        self.bad("missing clean payload")

    def test_obvious_nonreserved_destination(self):
        self.rows["payload"][0] = self.payload("dummy000", "clean", "Toy wording hxxps://somewhere[.]example")
        self.bad("non-reserved destination rejected")

    def test_tampered_text_digest(self):
        self.rows["payload"][0][-1] = "0" * 64
        self.bad("prepared text digest mismatch")

    def test_exact_paired_format_accepted_and_content_change_rejected(self):
        self.rep["paired_condition"] = "lf_crlf_format_only"
        first = "Made-up first line.\nhttps://lunar.invalid/song"
        self.rows["payload"][0] = self.payload("dummy000", "clean", first)
        self.rows["payload"].append(self.payload("dummy000", "format", first.replace("\n", "\r\n")))
        self.write()
        self.assertEqual(self.launch()["counts"]["paired"], {"legitimate": 1, "phishing": 0})
        self.rows["payload"][-1] = self.payload("dummy000", "format", first.replace("first", "different"))
        self.bad("exact predeclared LF/CRLF pair")

    def gate_args(self):
        (self.bundle / "models").mkdir(exist_ok=True)
        auth = self.bundle / "auth.json"
        auth.write_text("{}")
        return ["--authorization", str(auth), "--authorization-sha256", v.digest_bytes(auth.read_bytes()),
                "--evidence", str(self.bundle / "evidence.pdf"), "--isolation", str(self.bundle / "isolation.json"),
                "--registry", str(self.bundle / "models/r.json"), "--project", str(self.bundle),
                "--out", str(self.bundle / "aggregate.json")]

    def test_no_execution_with_missing_authorization(self):
        self.write()
        self.launch("--execute", code=2, error="explicit reviewed authorization")
        self.assertFalse((self.bundle / "aggregate.json").exists())

    def test_validation_rejects_execution_arguments(self):
        self.write()
        self.launch("--validate-only", *self.gate_args(), code=2, error="not accepted in validation-only")

    def test_fixture_cannot_enter_execution_with_gate_flags(self):
        args = self.gate_args()
        self.write()
        self.launch("--execute", *args, code=2, error="fictional fixtures are validation-only")
        self.assertFalse((self.bundle / "aggregate.json").exists())

    def test_metadata_only_production_profile_rejects_unbound_approval(self):
        self.fixture = False
        self.rep["scope"] = "selected_descriptive_english"
        args = self.gate_args()
        (self.bundle / "models/r.json").write_text("{}")
        self.write()
        args[3] = "f" * 64
        self.launch("--execute", *args, code=2, error="record digest not independently pinned")
        self.assertFalse((self.bundle / "aggregate.json").exists())

    def test_metadata_only_profile_rejects_isolation_without_proof(self):
        self.fixture = False
        self.rep["scope"] = "selected_descriptive_english"
        args = self.gate_args()
        self.write()
        written = self.bundle / "evidence.pdf"
        written.write_bytes(b"fictional approval placeholder")
        registry = self.bundle / "models/r.json"
        registry.write_text("{}")
        proof = self.bundle / "isolation.json"
        proof.write_text("{}")
        approval = {"track": v.TRACK, "decision": "execute_frozen_descriptive_protocol",
                    "allow_inference": True, "approved_at_utc": "2026-01-01T00:00:00Z",
                    "cohort_lock_sha256": v.digest_bytes((self.bundle / "cohort-lock.json").read_bytes()),
                    "registry_sha256": v.digest_bytes(registry.read_bytes()),
                    "written_evidence_sha256": v.digest_bytes(written.read_bytes()),
                    "isolation_sha256": v.digest_bytes(proof.read_bytes()), **dict.fromkeys(v.REVIEW_FLAGS, True)}
        auth = self.bundle / "auth.json"
        auth.write_text(json.dumps(approval))
        args[3] = v.digest_bytes(auth.read_bytes())
        self.launch("--execute", *args, code=2, error="missing reviewed isolated runtime evidence")
        self.assertFalse((self.bundle / "aggregate.json").exists())

    def test_aggregate_shape_failure_and_fixed_fallback(self):
        labels = {"fictiona": 0, "fictionb": 1}
        out = results.aggregate(labels, {"fictiona": (None, "adapter_failure", 2., 0, 0),
                                          "fictionb": (1, "invalid_frozen_fallback", 3., 4, 1)})
        self.assertEqual(out["failed"], 1)
        self.assertEqual(out["confusion_matrix"], {"tn": 0, "fp": 0, "fn": 0, "tp": 1})
        self.assertIsNone(out["metrics"]["f1"])
        self.assertEqual(out["matrix_coverage"], "scored_subset_only")
        self.assertEqual(out["latency_ms"]["p50"], 2.5)
        self.assertEqual(len(results.TRIALS), 8)
        self.assertEqual(sum(map(len, results.TRIALS.values())), 18)
        self.assertNotIn("fictiona", json.dumps(out))


if __name__ == "__main__":
    unittest.main()
