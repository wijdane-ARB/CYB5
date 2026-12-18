"""Integration smoke test; fabricated toy labels only, never benchmark results."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from score_common import SYSTEMS, COMMON, REVIEW_FLAGS, VIEWS

def write(p, fields, data):
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f); w.writerow(fields); w.writerows(data)
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    approval, manifest, predictions, out=(root/x for x in ("approval.json","keys.csv","predictions.csv","out.json"))
    rows=[("toy0",0,"fixture-a"),("toy1",1,"fixture-a"),("toy2",0,"fixture-b"),("toy3",1,"fixture-b")]
    write(manifest,("key","label","source",*VIEWS),[(*r,1,1,1) for r in rows])
    approve=dict.fromkeys(REVIEW_FLAGS,True)
    approve.update(approved=True,private_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    data=[(key,sysname,trial,view,y if view=="clean" or key!="toy1" else 0,1.)
          for sysname,trials in SYSTEMS.items() for trial in trials
          for view in COMMON for key,y,_ in rows]
    fields=("key","system","trial","condition","prediction","ms")
    write(predictions,fields,data)
    cmd=[sys.executable,"-B",str(Path(__file__).with_name("score_common.py")),"--approval",str(approval),"--manifest",str(manifest),"--predictions",str(predictions),"--out",str(out)]
    approval.write_text(json.dumps(dict(approve,approved=False)),encoding="utf-8")
    assert subprocess.run(cmd,capture_output=True).returncode != 0 and not out.exists()
    approval.write_text(json.dumps(approve),encoding="utf-8")
    subprocess.run(cmd,check=True)
    result=json.loads(out.read_text(encoding="utf-8"))
    row=next(r for r in result["per_trial"] if r["condition"]=="paired_text")
    assert row["measures"]["fn"]==1 and row["measures"]["tn"]==2
    assert abs(row["f1_degradation"]-1/3)<1e-12
    assert all(x not in out.read_text() for x in ("toy1","fixture-a"))
    out.unlink()
    write(predictions,fields,data[:-1])
    assert subprocess.run(cmd,capture_output=True).returncode != 0 and not out.exists()
print("Smoke test passed: gate, coverage, paired F1, confusion counts and aggregate redaction")
