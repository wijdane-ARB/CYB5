# CYB-5 · Audit follow-up (14 December 2026)

Audit-only continuation of the PhishFuzzer English descriptive track, pinned public release [DataPhish/PhishFuzzer at 2dd52fd](https://github.com/DataPhish/PhishFuzzer/tree/2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5); SHA-256 of source bytes `394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765`. Cite Toth, Gruschka and Bisztray; CC BY-NC 4.0 according to the publisher’s pinned notice. The publisher reports anonymized sources but only one provenance stratum is identifiable. Instructor support for the narrower descriptive scope was reported by Wijdane; no approval to execute was inferred.

## Verified reconciliation
| URL comparison with the native field | Both fields strictly usable, phishing / legitimate | Disjoint strict keys, phishing / legitimate |
|---|---:|---:|
| Lexical extraction, body only | 4 / 26 | 2 / 12 |
| Frozen Exp42 extraction, body only | 4 / 26 | 2 / 12 |
| Lexical extraction, subject + body | 4 / 26 | 2 / 11 |
| Frozen Exp42 extraction, subject + body | 4 / 26 | 2 / 11 |

**14 versus 13 is a field-scope difference, not an extractor discrepancy** for this count. One legitimate subject supplies a matching native URL. This does not establish perfect extractor equivalence: strict-key eligibility is narrower than historical Exp42 token coverage. The earlier actual Exp42 diagnostic found 7/91 phishing and 29/87 legitimate with a subject/body token, versus strict native 67/91 and 74/87. Uniform inert values altered all 141 strict-native feature vectors. The literal marker [link] remains 21/91 versus 0/87 in the English manual stratum; do not treat it as content evidence.

## Grouping and quarantine
Text-only: 172 groups, 6 edges. Adding strict native keys: 170 groups. Including strict body keys: **169 groups** from 178, no groups mixing published labels. Four distinct union URL edges; the extra group merge is due to a body link. One legitimate row matches the publisher-public native URL field by full strict key; searching the added representations finds no additional row or associated group member. Keep it out of the review pool and future freeze; **177 still to review (91 phishing / 86 legitimate as published)**. After this audit quarantine, **135 strict-native groups (64/71)** are provisional only, before independent labels, adjudication, representation approval and freeze. Prior local audit found no full strict key overlap in 21 local reference views (shared hosts are not a full-key match).

The canonical key normalizes scheme/host and default port, retains query ordering and fragments, and is exclusively for auditing. No network request to message links. Do not publish candidate rows, URLs, review codes, logs, manifests or model assets.

The [grouping aggregates](grouping_aggregates.json) and [reference overlap and extraction aggregates](historical_audit_aggregates.jsonl) contain counts only.

## Reproduce audit and validate reviewer agreement tool
`python -B audit_phishfuzzer.py --seed PATH_TO_PINNED_SEED --integration PATH_TO_PINNED_CHECKOUT`

`python -B score_blind_agreement.py --self-test`

The grouping source verifies both dataset and historical extractor SHA-256 and extracts only audited definitions. The audit emits aggregate JSON, not case payloads. Agreement tests use synthetic, decision-only fixtures. Actual human results are pending. No inference, classifier loading, thresholds, training or final cohort.


Reference overlap and Exp42 feature audit (private historical references required):

`python -B audit_historical_url_overlap.py --seed-file PATH_TO_PINNED_SEED --project PATH_TO_PRIVATE_CYB5 --integration PATH_TO_PINNED_CHECKOUT`
