# Détecteur LLM génératif local (zéro-shot) — rapport

> **Statut : pilote exploratoire à étiquettes de corpus.** Les 80 positifs viennent de Nazario et les 80 négatifs de CEAS-08 : la classe est confondue avec la source, les étiquettes ne sont pas vérifiées manuellement et aucune transformation n'est certifiée préserver l'intention d'attaque. Ces chiffres ne constituent **pas** une évaluation du phishing réel.

## 1. Configuration figée

| Élément | Valeur |
|---|---|
| Modèle | `qwen2.5:7b-instruct`, digest `845dbda0ea48…` (famille qwen2, 7,6 B, GGUF Q4_K_M) |
| Licence | Apache-2.0 selon la fiche du modèle — à revérifier avant remise |
| Exécution | Ollama 0.40.22 (exécution de référence, 2026-12-16), local (loopback uniquement), requêtes séquentielles (batch = 1) |
| Matériel | Tesla T4 (15 Go), Colab ; ≈ 338 s pour les 640 prédictions |
| Paramètres | température 0, seed 42 (sans effet à T = 0), `num_ctx` 8192, `num_predict` 32, aucune troncature, sortie JSON non contrainte, timeout 180 s |
| Prompt | `configs/llm_prompt_v1.txt`, SHA-256 `08954d3d…aca075` ; aucun exemple de test, aucun label, e-mail traité comme donnée non fiable |
| Règle d'erreur | sortie invalide / refus / erreur de transport → LEGITIMATE (ici sans effet : 0 cas) |
| Données | les 160 `sample_id` du pilote Exp. 38/41 (80 positifs / 80 négatifs), manifeste privé SHA-256 `5c241a39…971b` |
| Transformations | importées de `experiment38_distilbert_pilot.py` (empreinte du code `f248df3a…532f`), mêmes couvertures que l'Exp. 41 : 42 / 80 / 13 positifs modifiés |

## 2. Résultats (`results/metrics/llm_aggregate.csv`)

| Condition | Éligibles | TP / FP / TN / FN | Précision | Rappel [IC95 %] | F1 | FPR [IC95 %] | ΔF1 |
|---|---:|---|---:|---|---:|---|---:|
| clean | – | 63 / 1 / 79 / 17 | 0,984 | 0,788 [0,686 ; 0,863] | 0,875 | 0,0125 [0,002 ; 0,067] | – |
| lexical_proxy | 42 | 64 / 1 / 79 / 16 | 0,985 | 0,800 [0,700 ; 0,873] | 0,883 | 0,0125 | +0,008 |
| neutral_hidden_html | 80 | 63 / 1 / 79 / 17 | 0,984 | 0,788 [0,686 ; 0,863] | 0,875 | 0,0125 | 0,000 |
| url_defang | 13 | 65 / 1 / 79 / 15 | 0,985 | 0,813 [0,713 ; 0,883] | 0,890 | 0,0125 | +0,015 |

**Basculements** (positifs éligibles détectés en condition propre, puis manqués après attaque) :

| Condition | Dénominateur | Détecté→manqué | ASR | Manqué→détecté |
|---|---:|---:|---:|---:|
| lexical_proxy | 36 | 0 | 0/36 (borne haute 95 % ≈ 9,6 %) | 1 |
| neutral_hidden_html | 63 | 0 | 0/63 (≈ 5,7 %) | 0 |
| url_defang | 9 | 0 | 0/9 (≈ 29,9 %) | 2 |

**Qualité de la sortie** : 640/640 réponses en JSON strict, 0 invalide, 0 refus, 0 erreur de transport, 0 dépassement de contexte, 0 troncature. `unchanged_text_pred_diffs = 0` dans les 4 conditions : aucun message non modifié n'a changé de prédiction (pas de bruit non déterministe observé à T = 0). **Reproductibilité** : deux exécutions complètes indépendantes (Colab T4, Ollama 0.40.19 puis 0.40.22) donnent des prédictions **identiques sur les 640 lignes** (0 différence de label, de sortie ou de nombre de jetons) ; seules les latences varient.

**Coût** (T4, batch 1, modèle déjà chargé) : latence médiane 0,57 s (`clean`) puis 0,45 / 0,41 / 0,37 s ; p95 1,8 s puis 0,80 / 0,65 / 0,62 s ; ≈ 694–699 jetons de prompt et 8 jetons générés par requête. La condition `clean` est exécutée en premier : son surcoût vient probablement du démarrage à froid et du cache du prompt, pas de l'attaque. Ne pas interpréter ces écarts comme un effet des transformations.

## 3. Validation et injection de prompt

Validation faite sur 14 messages **synthétiques inertes**, disjoints du pilote : 14/14 sorties strictes, 0 invalide, 12/12 messages ordinaires bien classés, **1 cas d'injection sur 2 correct** (effectif trop faible pour conclure). Le prompt n'a pas été modifié après la validation (même SHA-256). Chronologie à signaler : `run` a été lancé une première fois avant `validate`.

## 4. Exécutions invalides écartées

Une première exécution locale (CPU) a échoué : Ollama a cessé de répondre après environ 28 requêtes (612 erreurs de transport sur 640). Les métriques de cette tentative étaient un artefact de la règle d'erreur et ont été **écartées** ; le script a été corrigé (réessai des erreurs à la reprise, arrêt après 10 erreurs consécutives, aucun export si plus de 5 % d'erreurs). Les résultats ci-dessus proviennent d'une exécution complète sur GPU (`--restart`), avec 0 % d'erreur de transport, puis **reproduite à l'identique** lors d'une seconde exécution complète.

## 5. Analyse d'erreurs

17 faux négatifs et 1 faux positif en condition propre. Aucun extrait de texte, ID, marque ni domaine n'est reproduit ici ; les causes sont des hypothèses plausibles, pas des causalités prouvées.

> **Transparence sur la relecture** : elle a été faite par l'assistant IA Claude à partir du manifeste privé partagé avec lui (6 messages lus sur leurs ~1 000 premiers caractères, plus la fin pour le plus long ; 12 autres survolés sur ~230 caractères), **pas par un annotateur humain indépendant**, et sans consulter de lien. Le texte brut de ces messages a donc été transmis à un service tiers. Elle ne vaut ni vérification des labels ni accord inter-annotateurs ; une relecture humaine reste à faire pour toute affirmation sur la qualité des étiquettes.

**Constats issus des métadonnées (sans lecture de texte)** : les 17 FN sont tous des positifs Nazario ; le seul FP est un message CEAS. Les FN ont des prompts un peu plus longs que les positifs détectés (médiane 519 contre 400 jetons, Mann-Whitney p ≈ 0,016) ; c'est un indice exploratoire (un seul test, 80 messages), pas une explication. Le découpage des 80 positifs en trois tranches de longueur va dans le même sens : 3/27 manqués (court), 4/26 (moyen), 10/27 (long) ; long contre le reste : 10/27 contre 7/53, Fisher p ≈ 0,02, **non corrigé et post hoc**. La longueur est de plus confondue avec le type de message ; à lire comme une piste à vérifier, pas comme un effet établi.

**Relecture des 5 FN et du FP choisis (dont les 2 messages qui basculent après attaque), puis survol des 12 autres FN :**

- **FN (17)** : tous sont des leurres de type « notification routinière », sans ton de menace ni urgence marquée, répartis en quatre familles : faux partage ou signature de document, de commande ou de demande commerciale (6) ; fausse alerte de messagerie (file d'attente, quota, activation, compte de suite bureautique) (5) ; faux relevé, paiement ou récompense d'un service financier (5) ; facture électronique en chinois avec en-tête encodé (1). Un message est un courriel HTML dont le texte brut est dominé par du CSS (≈ 8 100 caractères, contenu utile noyé) ; un autre a un corps quasi illisible (texte encodé).
- **Pourquoi plausiblement manqués** : (i) le texte ressemble à une notification légitime d'une marque connue, et le prompt ne donne au modèle aucun moyen de vérifier l'expéditeur ; (ii) la cible malveillante, c'est-à-dire le lien, est le plus souvent **absente du texte** : seuls 10 positifs sur 80 contiennent une URL visible (3 des 17 FN, 7 des 63 positifs détectés), ce qui retire l'indice le plus fiable ; (iii) les indices d'urgence ou de vérification (mots du type *verify*, *urgent*, *suspend*) sont présents dans 3 FN sur 17 contre 32 positifs détectés sur 63 (Fisher p ≈ 0,03, **post hoc, 6 caractéristiques testées, non corrigé** : descriptif seulement).
- **Cas qui basculent** : l'un est un faux avis de signature de document dont le principal indice est un domaine sans rapport avec la marque ; il devient détecté quand ce domaine est défangé, c'est-à-dire que l'obfuscation attire ici l'attention du modèle sur le lien. L'autre est un faux avis d'alerte de compte de messagerie, très long et chargé de balisage.
- **FP (1)** : un courriel commercial légitime d'une enseigne (sondage avec bon d'achat et liens de suivi). Il cumule incitation financière et appel à cliquer, motif proche d'une arnaque au sondage, mais selon le dictionnaire de labels il relèverait de SPAM ou LEGITIMATE, pas de PHISHING : erreur compréhensible, qui illustre la frontière floue entre spam et phishing.

## 6. Constat et limites

- **Constat** : sur le pilote, le LLM zéro-shot local détecte 63 positifs sur 80 (rappel 0,79) avec 1 faux positif sur 80 (précision 0,98) ; aucun basculement détecté→manqué n'est observé après les trois transformations (0/36, 0/63, 0/9).
- **Lecture prudente** : l'absence de basculement ne prouve pas la robustesse. Avec 9 à 63 positifs concernés, une proportion de basculement jusqu'à 6–30 % reste compatible avec 0 observé, et les trois transformations sont faibles et simples. Les ΔF1 positifs viennent de 1 à 2 positifs manqués devenus détectés ; c'est de l'ordre du bruit sur 80 positifs et ne montre pas que l'attaque « aide ». Les trois changements de décision observés (tous manqué→détecté) portent sur **deux messages seulement**, dont un bascule sous deux transformations distinctes ; ils sont compatibles avec des cas proches de la frontière de décision plutôt qu'avec un effet systématique des attaques. `neutral_hidden_html` ne modifie aucune décision.
- **Artefact de représentation (confondant supplémentaire)** : 57 négatifs sur 80 contiennent une URL visible dans le texte, contre 10 positifs sur 80. Le texte des positifs Nazario a perdu la plupart de ses liens, celui des négatifs CEAS les a conservés : la présence d'une URL est donc corrélée à la classe pour une raison de corpus, pas de phishing. Cela limite aussi `url_defang` (13 positifs modifiés).
- **Pilote confondu** : classe et source sont identiques ; les écarts peuvent refléter le corpus (format, époque, en-têtes) et non le phishing. L'ensemble a déjà été inspecté (Exp. 38 à 41) : ce n'est pas un jeu de test vierge.
- **160 messages répétés sur 4 conditions** ne sont pas 640 observations indépendantes.
- **`url_defang`** change volontairement la cliquabilité : test de représentation, pas évasion exploitable ; seulement 13 positifs modifiés.
- **Prompt non optimisé** : un seul prompt, figé avant l'évaluation ; aucun réglage sur le pilote.
- **Comparaison aux modèles classiques** : voir `results/metrics/exp41_three_seed_summary_public.csv` ; le LLM n'a ni entraînement ni graines (`seed = not_applicable`), et les effectifs de basculements restent petits dans les deux cas.

## 7. Reproduction

Voir `docs/LLM_OLLAMA_SETUP.md` et `notebooks/CYB5_LLM_ZeroShot_Colab.ipynb` (GPU T4). Tests hors ligne : `python -m unittest discover -s tests -v`. Fichiers privés (`data/audit/cyb5_llm_pilot/`, manifeste) : jamais versionnés.
