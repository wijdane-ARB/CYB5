# Authentic English benchmark follow-up — 4 December 2026

**Archived search notes.** PhishFuzzer English was selected on 14 December 2026 for the descriptive benchmark. No further datasets are sought. For current decisions and gates see the [dedicated protocol](phishfuzzer/PROTOCOL.md).

Target: December 11 for experiments, December 16 final deadline (corrected by the project owner). Search was metadata-only; no new datasets were downloaded and no scores were used to rank candidates.

| Lead | Why it stays unapproved |
|---|---|
| [Dandotiya et al., institutional email material](https://pmc.ncbi.nlm.nih.gov/articles/PMC12913612/) | Best route for a new controlled English corpus: institutional, source-proximate material is described. Data availability says email samples are not public and may be available deidentified upon request. The paper's large sample count refers to a website dataset, not a verified equivalent collection of emails. A definite matched legitimate/phishing release, written reuse permission, sample provenance and common URL representation have not been established. |
| [Phishing Pot dataset card](https://github.com/rf-peixoto/phishing_pot/blob/main/DATASET_CARD.md) | New public source for potential authentic positives from real inboxes, with CC BY-NC 4.0 terms and mixed unsolicited traffic. No independently labeled legitimate control cohort from the same collection or validated ordinary-spam exclusion was found. Pairing it with a completely different ham archive would risk reintroducing source-class confounding. |
| [message-corpus README](https://github.com/cw-l/message-corpus) | Real redacted submitted email/SMS, but its publicly described scope is reported spam, scams and phishing rather than a paired legitimate cohort; it cannot support a comparable FPR. |
| [EPVME](https://github.com/sunknighteric/EPVME-Dataset/) | Real source material, but broad malicious-class semantics and reuse of Nazario/SpamAssassin; no item-level verified fresh binary phishing/legitimate split demonstrated. |
| [Balanced merged corpus](https://github.com/Manar-ibr/Phishing-Email-Detection-Dataset) | The authors pool spam, scam and phishing into the positive class; this is a label mismatch even if a different split could be constructed. |

The actionable English path is a sanctioned deidentified release with both classes sampled from the same collection mechanism (or both classes represented within each source stratum) and an item-level review ledger. Ask for transparent rights, mailbox/time stratum labels, ordinary spam exclusion, adjudication and inert link representation. Do not ask for raw URLs or recipient identity. Freeze all artifacts before any model predicts. This is a follow-up lead, not evidence the needed rows are already available. No external contact was made.

## Draft to request instructor approval — not sent

Could you confirm in writing whether we may run the proposed CYB-5 descriptive comparison in an isolated environment with no egress? It uses published Spanish mixed-origin labels, identical plain-text inputs with reserved .invalid placeholders for links, frozen models, and a paired LF/CRLF serialization check. No email delivery, live links, real target, or evasive rewriting is involved. We would report this as representation sensitivity, not as authentic real-world adversarial robustness. Please also let us know if you can provide an offline lab runtime or refer us to an approved deidentified English corpus with independently reviewed legitimate and phishing labels.
