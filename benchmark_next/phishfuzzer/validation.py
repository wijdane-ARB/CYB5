"""Pure stdlib validation for the private English track. No model or network imports."""
import collections
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

TRACK = "phishfuzzer_english_v1"
FIELDS = {
    "inventory": ("key", "group"),
    "manifest": ("key", "group", "label", "review", "link_present"),
    "exclusions": ("key", "group", "reason"),
    "payload": ("key", "condition", "representation_id", "text", "text_sha256"),
}
REASONS = frozenset(("historical_overlap", "publisher_public_overlap", "duplicate_group",
                     "spam", "uncertain", "no_eligible_link", "other_predeclared"))
CODE_FILES = (
    "benchmark_next/run_phishfuzzer_english.py", "benchmark_next/run_common.py",
    "benchmark_next/score_common.py", "benchmark_next/phishfuzzer/validation.py",
    "benchmark_next/phishfuzzer/results.py", "benchmark_next/phishfuzzer/PROTOCOL.md",
)
REVIEW_FLAGS = ("independent_labels_adjudicated", "grouping_and_overlap_reviewed",
                "common_input_approved", "inert_payload_reviewed", "all_models_frozen")
SHA = re.compile(r"[0-9a-f]{64}\Z")
OPAQUE_KEY = re.compile(r"[a-zA-Z0-9_-]{8,64}\Z")
POLICY_ID = re.compile(r"[a-z0-9_-]{3,64}\Z")
# An independent review guard for URLs seen by the unchanged Exp42 lexical parser.
_EXP42_URL = re.compile(r"""(?i)\b(?:https?://|www\.)[^\s<>"']+""")
_URL_LIKE = re.compile(r"""(?i)(?:https?://|www\.)[^\s<>"']+""")
_ACTIVE = re.compile(r"(?i)\b(?:file|data|javascript|vbscript|mailto|ftp|tel):|"
                     r"<\s*(?:script|iframe|form|object|embed|svg|img|link|meta|base|video|audio)\b|"
                     r"\b(?:src|href|srcset|action|on[a-z]+)\s*=")
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+invalid\Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_ok(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def require_digest(raw, expected, description):
    require(sha_ok(expected) and digest_bytes(raw) == expected, description)


def file_digest(path, expected, description):
    require(sha_ok(expected), description)
    with Path(path).open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, description)


def json_record(raw, description):
    def strict_pairs(pairs):
        obj = {}
        for key, val in pairs:
            require(key not in obj, description)
            obj[key] = val
        return obj
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=strict_pairs)
    require(isinstance(payload, dict), description)
    return payload


def csv_rows(raw, fields):
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, strict=True)
    require(tuple(reader.fieldnames or ()) == fields, "unexpected CSV header")
    for row in reader:
        require(None not in row and None not in row.values(), "ragged CSV row")
        yield row


def nonzero_int(value):
    return type(value) is int and value > 0


def lexical_guard(text):
    """Reject obvious active destinations; not a sanitizer or proof of inertness."""
    require(bool(text.strip()) and len(text) <= 100_000 and
            all(char in "\r\n\t" or char.isprintable() for char in text), "invalid input text")
    normalized = re.sub("hxxps?", lambda m: m.group().replace("xx", "tt").replace("XX", "TT"),
                        text, flags=re.I)
    for left, right in (("[.]", "."), ("(.)", "."), ("{.}", "."), ("[:]", ":"), ("[@]", "@")):
        normalized = normalized.replace(left, right)
    require(not _ACTIVE.search(normalized), "active content rejected")
    for item in _URL_LIKE.findall(normalized):
        token = item.rstrip(".,;:!?)]}")
        try:
            u = urlsplit(token if "://" in token else "//" + token)
            good = (u.hostname is not None and _HOST.fullmatch(u.hostname) and
                    u.username is None and u.password is None and u.port is None)
        except ValueError:
            good = False
        require(good, "non-reserved destination rejected")
    return bool(_EXP42_URL.search(normalized))


@dataclass(frozen=True)
class Cohort:
    fixture: bool
    labels: dict
    payload: dict
    eligible: frozenset
    link_presence: dict
    policy: dict
    counts: dict
    lock_digest: str


def read_cohort(bundle, root, purpose):
    """Read and hash exact private bytes; do not access adapters, registries or network."""
    paths = {
        "policy": bundle / "representation.json",
        **{kind: bundle / (kind + ".csv") for kind in FIELDS},
    }
    lock_raw = (bundle / "cohort-lock.json").read_bytes()
    lock = json_record(lock_raw, "invalid cohort lock")
    require(set(lock) == {"track", "fixture", "files", "code_sha256"} and
            lock["track"] == TRACK and type(lock["fixture"]) is bool and
            all(isinstance(lock[k], dict) for k in ("files", "code_sha256")),
            "unexpected cohort lock schema")
    require(purpose != "inference" or lock["fixture"] is False,
            "fictional fixtures are validation-only")
    require(set(lock["files"]) == set(paths), "cohort lock file list mismatch")
    require(set(lock["code_sha256"]) == set(CODE_FILES), "cohort lock code list mismatch")
    for name in CODE_FILES:
        file_digest(root / name, lock["code_sha256"][name], "pinned execution code mismatch")
    values = {kind: path.read_bytes() for kind, path in paths.items()}
    for kind, raw in values.items():
        require_digest(raw, lock["files"][kind], "cohort file digest mismatch")
    policy = json_record(values["policy"], "invalid representation policy")
    require(set(policy) == {"representation_id", "scope", "common_exact_text",
                            "paired_condition", "coverage_rule", "minimum_per_class",
                            "other_exclusion_rule_documented"} and
            isinstance(policy["representation_id"], str) and POLICY_ID.fullmatch(policy["representation_id"]) and
            policy["scope"] == ("fictional_fixture" if lock["fixture"] else "selected_descriptive_english") and
            policy["common_exact_text"] is True and
            policy["paired_condition"] in ("none", "lf_crlf_format_only") and
            policy["coverage_rule"] in ("url_required", "all_rows_declared") and
            nonzero_int(policy["minimum_per_class"]) and
            type(policy["other_exclusion_rule_documented"]) is bool, "representation policy is invalid")

    inventory = {}
    for row in csv_rows(values["inventory"], FIELDS["inventory"]):
        key, group = row["key"], row["group"]
        require(OPAQUE_KEY.fullmatch(key) and OPAQUE_KEY.fullmatch(group) and key not in inventory,
                "invalid or duplicate inventory key")
        inventory[key] = group
    exclusions, excluded_counts, quarantined, duplicates = set(), collections.Counter(), set(), set()
    for row in csv_rows(values["exclusions"], FIELDS["exclusions"]):
        key, group, reason = row["key"], row["group"], row["reason"]
        require(inventory.get(key) == group and key not in exclusions and reason in REASONS,
                "unknown, duplicate or invalid exclusion")
        require(reason != "other_predeclared" or policy["other_exclusion_rule_documented"],
                "unspecified additional exclusion rule")
        require(reason != "no_eligible_link" or policy["coverage_rule"] == "url_required",
                "link exclusion conflicts with representation policy")
        if reason in ("historical_overlap", "publisher_public_overlap"):
            quarantined.add(group)
        if reason == "duplicate_group":
            duplicates.add(group)
        exclusions.add(key)
        excluded_counts[reason] += 1
    labels, groups, links = {}, set(), {}
    for row in csv_rows(values["manifest"], FIELDS["manifest"]):
        key, group, label = row["key"], row["group"], row["label"]
        require(inventory.get(key) == group and key not in labels and key not in exclusions and
                group not in groups and group not in quarantined, "overlap or duplicate in eligible cohort")
        require(label in ("0", "1") and row["review"] in ("independent_agreement", "human_adjudicated") and
                row["link_present"] in ("0", "1"), "non-binary or unreviewed label or eligibility")
        labels[key] = int(label)
        groups.add(group)
        links[key] = (row["link_present"] == "1")
    require(set(inventory) == set(labels) | exclusions, "candidate partition has gaps")
    require(duplicates <= groups | quarantined, "duplicate exclusion has no retained or quarantined group")
    class_counts = collections.Counter(labels.values())
    require(all(class_counts[c] >= policy["minimum_per_class"] for c in (0, 1)),
            "eligible cohort fails predeclared class minimum")

    payload = {"clean": {}, "format": {}}
    for row in csv_rows(values["payload"], FIELDS["payload"]):
        key, cond, text = row["key"], row["condition"], row["text"]
        require(key in labels and cond in payload and key not in payload[cond] and
                row["representation_id"] == policy["representation_id"], "payload membership/representation mismatch")
        require_digest(text.encode("utf-8"), row["text_sha256"], "prepared text digest mismatch")
        require(lexical_guard(text) == links[key], "payload differs from declared link eligibility")
        if policy["coverage_rule"] == "url_required":
            require(links[key], "prepared text does not meet common link rule")
        payload[cond][key] = text
    clean, changed = payload["clean"], payload["format"]
    require(set(clean) == set(labels), "missing clean payload")
    require(len({digest_bytes(t.encode("utf-8")) for t in clean.values()}) == len(clean),
            "duplicate prepared clean payload")
    if policy["paired_condition"] == "lf_crlf_format_only":
        require(all("\r" not in t for t in clean.values()), "LF baseline is not canonical")
        expected = {key for key, t in clean.items() if "\n" in t}
        require(bool(expected) and set(changed) == expected and
                all(changed[key] == clean[key].replace("\n", "\r\n") for key in expected),
                "format condition is not the exact predeclared LF/CRLF pair")
    else:
        require(not changed, "undeclared paired condition")
    counts = {"candidates": len(inventory), "included": dict(legitimate=class_counts[0], phishing=class_counts[1]),
              "excluded": dict(sorted(excluded_counts.items())),
              "link_present": dict(legitimate=sum(links[k] and labels[k] == 0 for k in labels),
                                   phishing=sum(links[k] and labels[k] == 1 for k in labels)),
              "paired": dict(legitimate=sum(labels[k] == 0 for k in changed), phishing=sum(labels[k] == 1 for k in changed))}
    return Cohort(lock["fixture"], labels, payload, frozenset(changed), links, policy, counts,
                  digest_bytes(lock_raw))
