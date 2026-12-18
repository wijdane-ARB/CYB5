"""PhishFuzzer English descriptive track. Validation-only by default; no variants generated."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import sys
import time

from phishfuzzer import validation as v

ROOT = Path(__file__).resolve().parents[1]


def read_gate(a, cohort):
    """Reject stale or mismatched approvals before even importing model code."""
    v.require(all(getattr(a, key) is not None for key in
                  ("authorization", "authorization_sha256", "evidence", "isolation", "registry", "project", "out")),
              "explicit reviewed authorization, isolation evidence and output are required")
    a.project = a.project.resolve(strict=True)
    a.registry = a.registry.resolve(strict=True)
    v.require(a.registry.is_relative_to((a.project / "models").resolve()),
              "registry must remain within the private models directory")
    v.require(not a.out.exists() and not a.out.is_symlink() and a.out.parent.is_dir(),
              "a fresh aggregate output in an existing directory is required")
    raw = a.authorization.read_bytes()
    v.require_digest(raw, a.authorization_sha256, "authorization record digest not independently pinned")
    approved = v.json_record(raw, "invalid authorization record")
    expected = {"track", "decision", "allow_inference", "cohort_lock_sha256", "registry_sha256",
                "written_evidence_sha256", "isolation_sha256", "approved_at_utc", *v.REVIEW_FLAGS}
    v.require(set(approved) == expected and approved["track"] == v.TRACK and
              approved["decision"] == "execute_frozen_descriptive_protocol" and
              approved["allow_inference"] is True and all(approved[k] is True for k in v.REVIEW_FLAGS)
              and approved["cohort_lock_sha256"] == cohort.lock_digest,
              "explicit approval does not cover this cohort and protocol")
    now = datetime.now(timezone.utc)
    gate_time(approved["approved_at_utc"], now)
    v.file_digest(a.evidence, approved["written_evidence_sha256"], "written authorization evidence mismatch")
    registry_raw = a.registry.read_bytes()
    v.require_digest(registry_raw, approved["registry_sha256"], "private frozen registry changed")
    isolation_raw = a.isolation.read_bytes()
    v.require_digest(isolation_raw, approved["isolation_sha256"], "isolation evidence mismatch")
    proof = v.json_record(isolation_raw, "invalid isolation evidence")
    verify_isolation(proof, now, a)
    return v.json_record(registry_raw, "invalid frozen registry")


def gate_time(value, now):
    v.require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value),
              "review evidence needs a valid UTC timestamp")
    recorded = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    v.require(recorded <= now, "review evidence is future-dated")
    return recorded


def verify_isolation(proof, now, a):
    fields = {"track", "verified_at_utc", "namespace_id", "boot_id", "image_ref",
              "loopback_only_observed", "registry_verified_readonly",
              "no_docker_or_host_sockets", "ollama_loopback_only_observed"}
    v.require(set(proof) == fields and proof["track"] == v.TRACK and
              all(proof[key] is True for key in ("loopback_only_observed", "registry_verified_readonly",
                    "no_docker_or_host_sockets", "ollama_loopback_only_observed")) and
              isinstance(proof["image_ref"], str) and re.fullmatch(r"sha256:[0-9a-f]{64}", proof["image_ref"]),
              "missing reviewed isolated runtime evidence")
    recorded = gate_time(proof["verified_at_utc"], now)
    v.require((now - recorded).total_seconds() <= 4 * 3600, "runtime isolation evidence is stale")
    v.require(sys.platform == "linux" and platform.machine() in ("x86_64", "amd64"), "Linux/amd64 only")
    v.require(proof["namespace_id"] == os.readlink("/proc/self/ns/net") and
              proof["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              "runtime is not the same verified Linux namespace and boot")
    v.require({item.name for item in Path("/sys/class/net").iterdir()} == {"lo"},
              "network namespace has a non-loopback interface")
    v.require(not any(line.strip() for line in Path("/proc/net/route").read_text().splitlines()[1:]),
              "unexpected IPv4 route")
    path = Path("/proc/net/ipv6_route")
    if path.exists():
        v.require(all(line.split()[-1] == "lo" for line in path.read_text().splitlines() if line.split()),
                  "unexpected IPv6 route")
    listeners = []
    for proto in ("tcp", "tcp6"):
        path = Path("/proc/net") / proto
        if not path.exists():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) > 3 and fields[3] == "0A" and fields[1].endswith(":2CAA"):
                listeners.append((proto, fields[1]))
    v.require(listeners == [("tcp", "0100007F:2CAA")], "Ollama must listen on IPv4 loopback only")
    v.require(not any(os.environ.get(k) for k in os.environ
                      if k.lower() in ("all_proxy", "http_proxy", "https_proxy", "ftp_proxy", "docker_host")),
              "unexpected proxy or host socket configuration")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    v.require(os.geteuid() != 0 and status.get("NoNewPrivs", "").strip() == "1" and
              all(int(status[key], 16) == 0 for key in ("CapEff", "CapPrm", "CapAmb")) and
              not Path("/var/run/docker.sock").exists() and not Path("/run/docker.sock").exists(),
              "required least-privilege runtime controls are missing")
    for path in (ROOT, *(ROOT / name for name in v.CODE_FILES), a.bundle, a.project / "models", a.registry,
                 *(a.bundle / (kind + ".csv") for kind in v.FIELDS), a.bundle / "cohort-lock.json",
                 a.bundle / "representation.json", a.authorization, a.evidence, a.isolation):
        v.require(os.statvfs(path.resolve()).f_flag & os.ST_RDONLY, "private or code path is not mounted read-only")


def run_frozen(a, cohort, registry):
    """This function is reachable only with both CLI and reviewed-evidence gates open."""
    import run_common as core
    from phishfuzzer import results as r

    v.require(r.TRIALS == core.SYSTEMS, "frozen model matrix mismatch")
    impl = ("src/models/llm_detector.py", "src/models/url_features.py",
            "configs/llm_config_v1.json", "configs/llm_prompt_v1.txt")
    v.require(set(registry["implementation_sha256"]) == set(impl), "frozen implementation list mismatch")
    for name in impl:
        v.file_digest(ROOT / name, registry["implementation_sha256"][name], "frozen implementation changed")
    # Import only the pure historical string/feature helpers, not classifiers or Qwen yet.
    model_source = str(ROOT / "src/models")
    if model_source not in sys.path:
        sys.path.insert(0, model_source)
    from url_features import extract_urls
    for condition, payload in cohort.payload.items():
        for key, text in payload.items():
            core.validate_inert(text)
            v.require(bool(extract_urls(text)) == cohort.link_presence[key], "frozen URL coverage mismatch")
    doc = {"schema": r.FORMAT, "track": v.TRACK, "scope": "descriptive_only",
           "condition_protocol": cohort.policy["paired_condition"], "coverage_rule": cohort.policy["coverage_rule"],
           "cohort_counts": cohort.counts, "runtime": {
               "python": platform.python_version(), "platform": platform.system(), "machine": platform.machine(),
               "batch": 1, "distilbert_threads": 4, "warmups_per_adapter": 2,
               "latency": "wrapper wall-clock from frozen adapter invocation to return; excludes load and warmup",
           }, "trials": [], "statistics_across_seeds": [], "intervals": [], "summary_status": "not_started"}
    try:
        started = time.perf_counter_ns()
        models, distil, lock = core.adapters(registry, a.project)
        doc["runtime"]["shared_adapter_startup_ms"] = (time.perf_counter_ns() - started) / 1e6
    except (OSError, ImportError, KeyError, TypeError, RuntimeError, ValueError):
        doc["summary_status"] = "shared_adapter_startup_failed_no_results"
        doc["startup_failures"] = 1
        write_aggregate(a.out, doc)
        return 3

    records = {}
    def record(names, scorer, boot_ms=None):
        rows = {name: {"clean": {}, "format": {}} for name in names}
        failed_warmup = False
        warm_ms = 0.0
        if scorer is not None:
            start = time.perf_counter_ns()
            try:
                for _ in range(2):
                    scorer("Fixture: a meeting agenda is available for our team.")
            except Exception:
                failed_warmup = True
            warm_ms = (time.perf_counter_ns() - start) / 1e6
        for condition, payload in cohort.payload.items():
            for key, text in payload.items():
                elapsed = None
                if scorer is None or failed_warmup:
                    observations = [(None, "adapter_load_failure" if scorer is None else "warmup_failure", 0, 0)] * len(names)
                else:
                    start = time.perf_counter_ns()
                    try:
                        out = scorer(text)
                        observations = out if len(names) == 2 else (out,)
                        v.require(len(observations) == len(names) and all(
                            type(x[0]) is int and x[0] in (0, 1) and x[1] in ("ok", "strict", "lenient", "invalid")
                            and type(x[2]) is int and x[2] >= 0 and type(x[3]) is int and x[3] >= 0 for x in observations),
                            "invalid frozen adapter response")
                    except Exception:
                        observations = [(None, "adapter_failure", 0, 0)] * len(names)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                for name, (value, status, pt, gt) in zip(names, observations):
                    # Frozen Qwen policy turns a parser-invalid response into its configured binary decision.
                    rows[name][condition][key] = value, ("invalid_frozen_fallback" if status == "invalid" else status), elapsed, pt, gt
        for name, conditions in rows.items():
            records[name] = conditions, boot_ms, warm_ms

    expected_other = {(key, seed) for key in ("tfidf_lr", "url_lr", "url_rf", "qwen") for seed in r.TRIALS[key]}
    v.require(set(models) == expected_other, "frozen non-DistilBERT adapter list mismatch")
    for name, scorer in sorted(models.items()):
        record((name,), scorer)
    for seed in ("42", "123", "2026"):
        for kind in ("original", "adapted"):
            names = ((f"distil_{kind}_fixed", seed), (f"distil_{kind}_calibrated", seed))
            threshold = lock["checkpoints"][seed][kind + "_calibrated"]
            start = time.perf_counter_ns()
            try:
                scorer = distil(seed, kind == "adapted", (.5, threshold))
            except Exception:
                scorer = None
            record(names, scorer, (time.perf_counter_ns() - start) / 1e6)
            del scorer
    available = {"clean": cohort.labels}
    if cohort.eligible:
        available["format"] = {key: cohort.labels[key] for key in cohort.eligible}
    for (name, seed), (rows, boot_ms, warm_ms) in sorted(records.items()):
        for condition, labels in available.items():
            measured = r.aggregate(labels, rows[condition])
            item = {"system": name, "seed": seed, "condition": condition, "result": measured,
                    "adapter_startup_ms": boot_ms, "warmup_ms": warm_ms}
            if condition == "format":
                same = r.aggregate(labels, rows["clean"])
                a_f1, b_f1 = same["metrics"]["f1"], measured["metrics"]["f1"]
                item.update(clean_on_same_pairs=same, f1_degradation=(a_f1 - b_f1
                            if a_f1 is not None and b_f1 is not None else None))
            doc["trials"].append(item)
    failed = any(row["result"]["failed"] for row in doc["trials"])
    doc["summary_status"] = "incomplete_do_not_rank" if failed else "complete"
    doc["statistics_across_seeds"] = r.summarize(doc["trials"])
    # The trusted existing resampler uses the first cluster component for stratification.
    # Each manifest group has a single representative, so legitimate/phishing preserve the class ratio.
    clusters = {key: (str(label), key) for key, label in cohort.labels.items()}
    for trial, (views, _, _) in sorted(records.items()):
        for condition, labels in available.items():
            if len(set(labels.values())) != 2:
                continue
            if not all(views[cond][key][0] is not None for cond in ("clean", condition) for key in labels):
                continue
            clean = {key: views["clean"][key][0] for key in labels}
            preds = {trial: {"clean": clean}}
            if condition == "format":
                preds[trial]["format"] = {key: views["format"][key][0] for key in labels}
            scope = {} if condition == "clean" else {"format": set(labels)}
            intervals = core.paired_intervals(labels, scope, clusters, preds, draws=1000)
            for estimate in intervals:
                if estimate["condition"] == condition:
                    estimate.setdefault("system", trial[0])
                    estimate.setdefault("seed", trial[1])
                    doc["intervals"].append(estimate)
    write_aggregate(a.out, doc)
    return 3 if failed else 0


def write_aggregate(path, result):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="default; never imports or calls models")
    mode.add_argument("--execute", action="store_true", help="requires separately reviewed exact-run authorization")
    parser.add_argument("--bundle", required=True, type=Path, help="private cohort bundle or fictional fixture")
    for key in ("authorization", "evidence", "isolation", "registry", "project", "out"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--authorization-sha256", help="independently provided digest of the reviewed authorization")
    a = parser.parse_args(argv)
    try:
        if a.execute:
            v.require(all(getattr(a, key) is not None for key in
                          ("authorization", "authorization_sha256", "evidence", "isolation", "registry", "project", "out")),
                      "explicit reviewed authorization, isolation evidence and output are required")
        elif any(getattr(a, key) is not None for key in
                 ("authorization", "authorization_sha256", "evidence", "isolation", "registry", "project", "out")):
            v.require(False, "execution arguments are not accepted in validation-only mode")
        cohort = v.read_cohort(a.bundle, ROOT, "inference" if a.execute else "validation")
        if not a.execute:
            print(json.dumps({"track": v.TRACK, "mode": "validation_only", "status": "valid_shape_and_integrity",
                              "fixture": cohort.fixture, "counts": cohort.counts}, sort_keys=True))
            return 0
        return run_frozen(a, cohort, read_gate(a, cohort))
    except (csv.Error, json.JSONDecodeError, UnicodeError, OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        # Only authored guard messages are echoed; uncaught parsers/paths could carry private contents.
        detail = (str(exc) if type(exc) is ValueError and exc.__traceback__.tb_next is not None and
                  tail_name(exc.__traceback__) == "require" else "required input or runtime evidence failed validation")
        print("PhishFuzzer English stopped: " + detail, file=sys.stderr)
        return 2


def tail_name(tb):
    while tb.tb_next is not None:
        tb = tb.tb_next
    return tb.tb_frame.f_code.co_name


if __name__ == "__main__":
    sys.exit(cli())
