# CYB-5 external benchmark decision and experimental status
4 December 2026 | **No scientifically eligible final benchmark; no new common evaluation**

## Decision
The public SpearPhishMX v2 release is the strongest new downloadable candidate identified. It fails the frozen approval gate as a real-only benchmark, including as a separately declared Spanish cross-language evaluation. None of the plausible English alternatives met the same requirements. Corpus choice was based on authenticity, label provenance, source independence and URL representation, not model performance. No final cohort was approved, no prediction was made, and no controls were applied or scored. No weights, thresholds, prompts, annotations, or Experiment 43 results changed.

## SpearPhishMX v2: acquired and audited
I downloaded the publisher's exact CSV, README, schema and supplementary archive to a new Git-ignored private candidate directory, and verified all four file SHA-256 values against official metadata. Only the CSV was parsed for counts and text similarity. The supplementary documentation describes descriptive quality checks; the included third-party code was not executed. No email link was opened, resolved, or reactivated. The [CC BY 4.0 Mendeley Data release](https://data.mendeley.com/datasets/h4bxjk84jb/2), DOI 10.17632/h4bxjk84jb.2, provides intentionally sanitized bodies and defanged URL fields and describes defensive research use. No message body, recipient, link, row ID, or email fingerprint is included in the proposed public additions.

| Published label in this exact CSV | Rows | Subject and body present | Publisher URL count >0 | URL-like marker in sanitized body | Populated message date |
|---|---:|---:|---:|---:|---:|
| Legitimate (0) | 1,115 | 1,113 | 947 (84.9%) | 317 (28.4%) | 0 |
| Spear-phishing (1) | 1,891 | 1,891 | 1,889 (99.9%) | 1,611 (85.2%) | 0 |

The latest release has 3,006 rows and 3,004 unique normalized subject/body texts. Two pairs are exact after normalization and agree in label. At the prespecified 0.80 word-trigram Jaccard threshold, there are 1,451 within-release non-exact similarity pairs across 583 rows, including 198 cross-label pairs. A cross-label near-match is a review signal, not proof of mislabeling. URL metadata and body indicators are different measurements; do not feed metadata into only one detector or pass off coverage after sanitization as coverage in original mail. There is strong class dependence in the released representation's URL presence. No row-level collection or campaign field is available to quantify source or template confounding.

The [original conference paper](https://link.springer.com/chapter/10.1007/978-3-032-42770-0_12) reports three annotators and Krippendorff's alpha of 0.87 on a 150-email control sample, and describes a distinct 2,057-email sanitized experimental subset. That is good positive evidence about annotation quality, but does not map an independently verified authentic-only subset to this 3,006-row public release. The [published cross-corpus analysis](https://www.mdpi.com/2624-800X/6/6/213) explicitly describes operational mail mixed with additional attack variants and says the share of those variants is not available. I checked the CSV header, data dictionary and supplemental documentation: there is no row-level authentic/generated flag, collection stratum, reviewer evidence, or campaign key, and the date field is empty. Opaque IDs, visual cues, and near-match clusters cannot substitute for provenance. I did not guess which messages are authentic, infer provenance from model behavior, or redefine the benchmark to admit simulated messages.

## Historical overlap
Using NFKC, casefolding and whitespace normalization for exact matches and URL/address-masked word-trigram Jaccard >=0.80 for near matches, I checked the new release against the available historical text views:

- **No exact match** against any checked reference.
- **366 candidate rows have a lexical near-match to previously scored SpaPhish**, when references use subject and body; 256 match the separate body-only reference representation. The two counts describe alternate views and must **not** be added. This is evidence of lexical overlap that must be reviewed or excluded, not proof the same underlying message was reused.
- No qualifying comparison match against the full processed CEAS (39,100), curated Enron (4,616), Nazario (1,564), Exp43 candidate manifest (600), Exp38 pilot (160), external pilot v1/v2 or v5, synthetic and original-exploratory partitions, or the three historical MeAJOR model partitions (104,453). These counts do not prove no shared paraphrase, campaign, unrecorded exposure, or foundation-model pretraining overlap.

Even if all flagged SpaPhish similarities were set aside, the authentic-only and source-diversity checks would still fail. Do not freeze an evaluation manifest for this candidate.

## English alternatives considered

| Candidate | Scientific reason not to approve |
|---|---|
| [IWSPA-AP original shared task](https://ceur-ws.org/Vol-2124/invited_paper_1.pdf) | Enron and Nazario reuse; organizer-created synthetic messages in one task; all URLs normalized to a single placeholder. Original task access does not establish accessible, item-level authentic provenance for this project or comparable URL features. |
| [Institutional English email lead](https://pmc.ncbi.nlm.nih.gov/articles/PMC12913612/) | Publisher's data-availability statement says the institutional/Berkeley email samples are not publicly released and deidentified versions are available on request. No publicly downloadable, verifiably authentic mixed-class email release with comparable URL data was established. The paper's large sample count describes a website dataset, not an equivalent set of real emails. |
| [Rabin compilation](https://huggingface.co/datasets/drorrabin/phishing_emails-data) | Card traces rows to a repackaged Kaggle corpus, not independent collection and label adjudication. A public preview exposes CEAS lineage; no reliably independent subset was established. |
| [English v3 validation dataset](https://zenodo.org/records/23954793) | Mostly synthetic and the same lineage already used in CYB5. The 100 original/exploratory rows are not a fresh benchmark. |
| [MeAJOR](https://pmc.ncbi.nlm.nih.gov/articles/PMC13080633/) and [curated corpora release](https://zenodo.org/records/8339691) | Primarily reuse corpora already present in project data; inherited corpus labels require distinguishing ordinary spam from phishing. More rows do not supply a reliable independent mixed-class cohort. |
| [HIEF](https://www.mdpi.com/1999-4893/19/9/741) and [E-PhishGEN](https://doi.org/10.1145/3733799.3762967) | HIEF audits a subset of assembled legacy corpora; independent provenance for a new available cohort was not established. E-PhishGEN is generated and not suitable for a real-email holdout. |

## What can be submitted

| Metric/result status | What is defensible |
|---|---|
| Experiment 43 | Existing diagnostic only, 76 messages and three seeds. Original fixed-cutoff F1 .713 ± .041; adapted fixed-cutoff F1 .861 ± .018; original calibration FPR 4.9% with recall 72.4%. The diagnostic has source confounding. Preserve and cite the original report and per-seed aggregates for the complete ablation and error analysis. |
| Common clean/perturbed comparison | Not run. Eligible evaluation messages: none approved. No new F1, FPR, uncertainty, runtime, degradation, ranking, or model error counts are claimed. |
| Integration/reproducibility | Prior gated runner, private artifact registry and previously verified Ollama runtime remain unchanged. This addition contains a candidate-audit command and sanitized aggregates. No test run, no tuning, and nothing pushed. |
| Professor's comparison and deliverables | The independent LLM vs TF-IDF vs URL-feature comparison is still unmet. Report the negative benchmark-readiness finding, not an unsupported claim of adversarial robustness. Existing article/slides are not certified by this audit. The December 8 deadline and full deliverable checklist remain as documented in the local report. |

To reproduce the audit from the local proposal root, with the publisher-verified candidate in the private project data directory:

    D:\CYB5\.venv\Scripts\python.exe -X utf8 -B benchmark_next\audit_spearphish_candidate.py D:\CYB5

The nearest credible unlock is a publisher-supplied metadata-only map for the exact v2 release: authentic versus variant status, anonymized source and campaign identifiers, binary label verification or adjudication status, and a mapping to any independently reviewed real subset. Obtaining that map is not the same as authorizing the benchmark: it would still need documented mixed classes across sources, leakage review, and an independent approval before any inference. Do not request or redisclose original URLs.
