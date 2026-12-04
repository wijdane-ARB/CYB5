"""Synthetic guard tests; no checkpoint or runtime calls."""
from pathlib import Path
import subprocess
import sys
import tempfile
from run_common import validate_inert, paired_intervals, ROOT
sys.path.insert(0,str(ROOT))
from src.models.llm_detector import parse_output
assert parse_output('{"label":"LEGITIMATE"}') == ("LEGITIMATE","strict")
assert parse_output("unstructured") == (None,"invalid")
labels={str(i):i%2 for i in range(24)}
clusters={k:(str(int(k)//12),k) for k in labels}
changed={k:0 for k in labels}
ci=paired_intervals(labels,{"paired_text":set(labels)},clusters,{("toy","fixed"):{"clean":labels,"paired_text":changed}},draws=40)
assert ci[0]["f1_ci95"] == [1.0,1.0] and ci[1]["paired_f1_degradation_ci95"] == [1.0,1.0]

validate_inert("Team schedule: https://calendar.invalid/agenda")
for bad in ("https://fixture.example/unsafe","<script>bad</script>","file:/tmp/example"):
    try:
        validate_inert(bad)
    except ValueError:
        continue
    raise AssertionError("unsafe fixture passed")
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    (p/"approval.json").write_text('{"approved":false}',encoding="utf-8")
    result=subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("run_common.py")),
        "--approval",str(p/"approval.json"),"--manifest",str(p/"absent"),"--payload",str(p/"absent2"),
        "--registry",str(p/"absent3"),"--project",str(p/"absent4"),"--out",str(p/"out")],capture_output=True,text=True)
    assert result.returncode==2 and "before loading inputs or models" in result.stderr and not (p/"out").exists()
print("Runner guard checks passed; no inference")
