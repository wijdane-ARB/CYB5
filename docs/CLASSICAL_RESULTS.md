# Détection du phishing par email — Expériences et résultats

Ce README présente les expériences réalisées pour comparer la détection du phishing à partir du **contenu textuel des emails**, des **URLs** qu'ils contiennent et de leur **combinaison par Late Fusion**.

Le projet distingue trois volets :
- **Exp42** : expérience classique historique comparant des modèles URL-only et un modèle TF-IDF historique sur un pilote CEAS ;
- **Late Fusion** : comparaison texte seul, URL seule, fusion et fusion OU URL, entraînées à partir du split CEAS groupé ;
- **Test externe PhishFuzzer** : évaluation sur 178 emails anglais, avec deux représentations des mêmes emails.

> Les résultats de ces expériences ne doivent pas être mélangés : les corpus, modèles, seuils et protocoles diffèrent.

---

# 1. Exp42 — Résultats classiques (URL-only vs TF-IDF historique)

Cette expérience constitue une référence historique. Elle compare des modèles utilisant les caractéristiques des URLs à un modèle TF-IDF historique entraîné sur des templates.

## 1.1 Corpus et splits

- Pilote : `data/audit/cyb5_experiment38_pilot/pilot_manifest_ceas_only.csv`
  - 40 positifs CEAS_08 et 40 négatifs CEAS_08.
  - Couverture URL : 72,5 % pour les négatifs et 70 % pour les positifs.
- Données d'entraînement des modèles URL : `data/phishing_validation/processed/{train,val,test}.parquet`.
- Recouvrement exact avec le pilote : 0, selon `exp42_provenance.json`.
- Recouvrement proche : non évalué.

## 1.2 Modèles et seuils

| Modèle | Corpus d'entraînement | Seuil | Règle |
|---|---|---:|---|
| URL_LR | `phishing_validation` | 0,50 | `max_f1` sur validation |
| URL_RF (3 seeds) | `phishing_validation` | 0,50 | `max_f1` sur validation |
| TFIDF_HISTORIQUE | `phishing_validation` (templates) | 0,44 | Seuil historique (Wijdane) |

## 1.3 Résultats sur le pilote (n = 80)

| Modèle | F1 | Recall | FPR | Latence médiane (ms) |
|---|---:|---:|---:|---:|
| URL_LR | 0,553 | 0,525 | 0,375 | 0,693 |
| URL_RF | 0,497 ± 0,078 | 0,358 ± 0,072 | 0,075 | 28,21 |
| TFIDF_HISTORIQUE | 0,644 | 0,700 | 0,475 | 0,829 |

Ces résultats concernent uniquement le pilote de 80 emails et ne constituent pas une estimation définitive des performances en conditions réelles.

## 1.4 Robustesse

ASR conditionnel rapporté sur le sous-ensemble `all` :

| Condition | URL_LR ASR | URL_RF ASR | TF-IDF ASR |
|---|---:|---:|---:|
| `lexical_proxy` | N/A (n = 0 ; couverture 7,5 %) | N/A (n = 0 ; couverture 52,5 %) | 0,00 (n = 2) |
| `neutral_hidden_html` | 0,00 (n = 21) | 0,00 (effectif à vérifier dans les sorties) | 0,179 (n = 28) |
| `url_defang` | 0,00 (n = 21) | 0,00 (effectif à vérifier dans les sorties) | 0,700 (n = 20) |

Les valeurs `n = 14.3` de la version précédente semblent mélanger un effectif et un pourcentage. Elles sont volontairement signalées comme à vérifier plutôt que reprises comme des effectifs valides.

## 1.5 Messages sans URL et canonicalisation

- `featurize` retourne un vecteur de zéros lorsqu'aucune URL n'est extraite.
- Dans `phishing_validation`, la présence d'une URL est corrélée à la classe ; 49 % des messages ont une URL.
- Dans le pilote CEAS-only, la couverture est équilibrée (70 % des positifs et 72,5 % des négatifs).
- Dans ce pilote, 12 positifs sur 40 ne contiennent pas d'URL. Un modèle strictement URL-only ne peut pas les détecter à partir des caractéristiques URL.

`url_features.reverse_defang()` normalise notamment `hxxp(s)://` vers `http(s)://`, `[.]` vers `.`, `[:]` vers `:` et `[@]` vers `@`. Cette canonicalisation est appliquée avant l'extraction des URLs dans les évaluations concernées.

Le test `url_defang` indique que la faiblesse initialement observée venait de l'extraction/canonicalisation plutôt que nécessairement du classifieur URL. Les obfuscations Unicode (homoglyphes, caractères zero-width) ne sont pas couvertes par les vérifications rapportées ici.

## 1.6 Provenance et limites d'audit

- `exp42_provenance.json` rapporte `exact_overlap = {train: 0, val: 0, test: 0}`.
- `url_only_training.json` documente la sélection du seuil sur validation.
- `near_duplicate_audit.py` n'a pas été exécuté sur le pilote CEAS.

L'absence de recouvrement exact ne prouve pas l'absence de doublons proches ou de similarités entre messages.

---

# 2. Expérience Late Fusion — Texte, URL et combinaison

## 2.1 Objectif

Cette expérience compare quatre stratégies :
1. **Texte seul** : classification du sujet et du corps de l'email ;
2. **URL seule** : classification à partir des caractéristiques extraites des URLs ;
3. **Fusion** : combinaison des probabilités du modèle texte et du modèle URL ;
4. **Fusion OU URL** : un email est signalé si la fusion ou le modèle URL seul le signale.

L'objectif est de vérifier si les informations issues des URLs apportent un signal complémentaire au contenu textuel, notamment lorsque certains emails ne contiennent pas de lien.

## 2.2 Entraînement et sélection des seuils

Les modèles sont entraînés sur le split CEAS groupé :
- Entraînement : `ceas_group:train` ;
- Validation : `ceas_group:validation` ;
- Test interne : `ceas_group:test`.

Les seuils sont sélectionnés sur la validation avec la règle `max_recall_at_fpr` et une contrainte cible `max_fpr = 0.05`. Les seuils sauvegardés sont ensuite appliqués aux jeux de test sans réajustement sur ces jeux.

Pour la fusion, les probabilités utilisées pour entraîner le méta-classifieur sont obtenues par **Out-of-Fold (OOF)**. Lorsque les groupes sont fournis, la validation croisée utilise `StratifiedGroupKFold`. Les groupes sont construits à partir du domaine enregistré de la première URL extraite ; les emails sans URL reçoivent un identifiant de groupe individuel.

## 2.3 Architecture de la Late Fusion

Le modèle texte utilise un pipeline TF-IDF avec régression logistique. Les URLs sont masquées avant la vectorisation.

Le modèle URL est construit avec `make_model_v2` ; la configuration utilisée par défaut dans l'expérience est `ens`.

Le méta-classifieur reçoit trois caractéristiques :

\[
z = [\operatorname{logit}(p_{\text{text}}),
h \times \operatorname{logit}(p_{\text{URL}}), h]
\]

où \(p_{\text{text}}\) et \(p_{\text{URL}}\) sont les probabilités phishing des deux modèles, et \(h=1\) si une URL est détectée, sinon \(h=0\). La fonction logit est définie par \(\operatorname{logit}(p)=\log(p/(1-p))\).

Lorsque l'email ne contient pas d'URL détectée, la contribution URL est neutralisée. La fusion peut donc exploiter le texte même en l'absence de lien.

Le méta-classifieur est une régression logistique entraînée sur les prédictions OOF. Après cette étape, les modèles de base sont réentraînés sur l'ensemble du train.

**Fusion OU URL** n'est pas un modèle entraîné supplémentaire : c'est une règle de décision qui combine les prédictions binaires de la fusion et du modèle URL.

## 2.4 Résultats sur CEAS et le jeu de test supplémentaire

Résultats rapportés par `exp_fusion.py` :

| Modèle | CEAS F1 | CEAS Recall | CEAS FPR | Autre F1 | Autre Recall | Autre FPR | Taux prédit phishing sur Nazario |
|---|---:|---:|---:|---:|---:|---:|---:|
| Texte | 0,985 | 0,999 | 0,028 | 0,688 | 1,000 | 0,917 | 0,608 |
| URL | 0,772 | 0,633 | 0,007 | 0,000 | 0,000 | 0,000 | 0,007 |
| Fusion | 0,986 | 0,997 | 0,025 | 0,715 | 1,000 | 0,809 | 0,508 |
| Fusion OU URL | 0,983 | 0,997 | 0,032 | 0,715 | 1,000 | 0,809 | 0,510 |

Le jeu de test supplémentaire correspond à `data/phishing_validation/processed/test.parquet`.

**Interprétation :**
- Sur CEAS, texte et fusion obtiennent des résultats proches. Ces différences faibles ne démontrent pas à elles seules une supériorité statistique de la fusion.
- Sur le jeu supplémentaire, le rappel est de 1,0 pour le texte et la fusion, mais le FPR est très élevé : 0,917 pour le texte et 0,809 pour la fusion.
- La fusion réduit le FPR par rapport au texte seul sur ce jeu, mais un FPR de 0,809 reste trop élevé pour un usage opérationnel.
- Sur Nazario, le script calcule la proportion de messages prédits comme phishing. Cette valeur est un **taux de prédiction**, pas un rappel, car ce calcul n'utilise pas les labels de vérité terrain.

La figure `results/figures/fusion_comparaison.png`, générée par `exp_fusion.py`, compare les stratégies et inclut le test de conflit synthétique : des emails légitimes CEAS sans URL auxquels une URL Nazario est ajoutée. Ce test est un stress test artificiel, pas un scénario d'attaque collecté naturellement.

---

# 3. Évaluation externe sur PhishFuzzer

## 3.1 Source et constitution du jeu

Le script `src/evaluation/test_phishfuzzer.py` utilise :

`data/external/phishfuzzer/PhishFuzzer_emails_original_seed_v1.json`

Les enregistrements sont filtrés avec :
- `Source = Manual` ;
- `Language = en` ;
- `Type` égal à `Phishing` ou `Valid`.

Le sous-ensemble contient **178 emails anglais** : 91 phishing et 87 légitimes.

La source est attribuée à Toth, Gruschka et Bisztray, *PhishFuzzer*, arXiv:2511.21448. Le script indique une licence CC BY-NC 4.0.

Le script rapporte un recouvrement de 0 avec `ceas_clean.csv` et `nazario_external.csv`, selon un contrôle basé sur le préfixe normalisé de 200 caractères du corps, pour 173 clés comparables. Ce contrôle ne suffit pas à exclure tous les doublons proches.

## 3.2 Deux représentations des mêmes emails

Le test compare deux versions des mêmes 178 emails :
- **`corps`** : sujet + corps, après suppression des marqueurs littéraux `[link]` ;
- **`avec_liens`** : même sujet et même corps, avec les URLs du champ `URL` ajoutées à la fin du texte, sauf si la chaîne URL est déjà présente dans le corps.

Les URLs ne sont jamais ouvertes. Cette représentation augmentée ne reconstitue pas le HTML/MIME original, les ancres ou la position des liens.

Le nombre d'emails dans lesquels `extract_urls` détecte au moins une URL est :

| Représentation | Phishing avec URL | Légitimes avec URL |
|---|---:|---:|
| `corps` | 7 | 29 |
| `avec_liens` | 72 | 77 |

La suppression du marqueur `[link]` ne garantit donc pas que toutes les URLs soient absentes de `corps`.

## 3.3 Résultats PhishFuzzer

Les modèles et seuils sauvegardés par `exp_fusion.py` sont réutilisés. Aucun entraînement ni réglage de seuil n'est effectué sur PhishFuzzer.

| Représentation | Modèle | TP | FN | FP | TN | F1 | Recall | FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| corps | Texte | 64 | 27 | 36 | 51 | 0,670 | 0,703 | 0,414 |
| corps | URL | 0 | 91 | 0 | 87 | 0,000 | 0,000 | 0,000 |
| corps | Fusion | 56 | 35 | 28 | 59 | 0,640 | 0,615 | 0,322 |
| corps | Fusion OU URL | 56 | 35 | 28 | 59 | 0,640 | 0,615 | 0,322 |
| avec_liens | Texte | 66 | 25 | 36 | 51 | 0,684 | 0,725 | 0,414 |
| avec_liens | URL | 6 | 85 | 0 | 87 | 0,124 | 0,066 | 0,000 |
| avec_liens | Fusion | 67 | 24 | 38 | 49 | 0,684 | 0,736 | 0,437 |
| avec_liens | Fusion OU URL | 68 | 23 | 38 | 49 | 0,690 | 0,747 | 0,437 |

Les intervalles de confiance à 95 % calculés par la méthode de Wilson sont enregistrés dans `results/metrics/test_phishfuzzer.csv`.

### Interprétation

Sur la représentation `avec_liens` :
- le modèle texte détecte 66 phishing sur 91 (rappel 72,5 %), avec un FPR de 41,4 % ;
- le modèle URL détecte 6 phishing sur 91 (rappel 6,6 %), sans faux positif dans cet échantillon ;
- la fusion détecte 67 phishing sur 91 (rappel 73,6 %), mais son FPR monte à 43,7 % ;
- la règle Fusion OU URL détecte 68 phishing sur 91 (rappel 74,7 %), avec le même FPR de 43,7 %.

La fusion gagne donc un email phishing par rapport au texte seul, mais produit deux faux positifs supplémentaires. La règle Fusion OU URL gagne deux détections supplémentaires, tout en conservant 38 faux positifs. Ces écarts restent modestes et ne démontrent pas une amélioration globale de la fusion.

Le faible rappel du modèle URL suggère que les caractéristiques URL apprises sur CEAS se transfèrent difficilement à cet échantillon PhishFuzzer. Des vérifications supplémentaires sont nécessaires pour distinguer un décalage de distribution d'un problème d'extraction ou de représentation des URLs.

**Point de contrôle :** les prédictions du modèle texte changent entre `corps` et `avec_liens` (64 à 66 TP), alors que le pipeline masque les URLs. Si toutes les URLs ajoutées étaient reconnues et masquées de manière identique, les entrées du modèle texte devraient rester identiques. Il faut donc comparer les textes après `MaskUrls` dans les deux versions avant d'attribuer cette différence à l'apport des URLs.

La figure `results/figures/test_phishfuzzer.png`, générée par `test_phishfuzzer.py`, compare le rappel et le FPR des quatre stratégies dans les deux représentations.

---

# 4. Limites générales

1. **Taille de PhishFuzzer :** le sous-ensemble contient 178 emails seulement ; les métriques restent sensibles à quelques exemples.
2. **Reconstruction des emails :** `avec_liens` ajoute les URLs du champ `URL` à la fin du texte. Il ne reconstitue pas le HTML/MIME original, les ancres ou la position des liens.
3. **Masquage des URLs :** retirer `[link]` ne garantit pas que le corps ne contienne plus de lien. La cohérence du masquage entre les deux représentations doit être auditée.
4. **Généralisation :** les FPR élevés sur les jeux externes montrent que les seuils déterminés sur CEAS ne garantissent pas le même comportement sur d'autres corpus.
5. **Doublons :** les contrôles de recouvrement exact ou par préfixe ne remplacent pas un audit complet des doublons proches.
6. **Significativité :** les petites différences de rappel entre texte et fusion ne suffisent pas à conclure à une supériorité statistique. Une comparaison appariée sur les mêmes emails est nécessaire.
7. **Test de conflit :** l'ajout d'une URL Nazario à des emails légitimes CEAS est un test synthétique, pas un scénario d'attaque naturellement collecté.
8. **Exp42 :** les résultats du pilote de 80 emails sont exploratoires et ne doivent pas être comparés directement aux nouvelles expériences, car les données et protocoles diffèrent.

---

# 5. Reproduction

Exécuter les commandes depuis la racine du dépôt, dans l'environnement Python du projet.

## 5.1 Exp42 — Expérience classique historique

Entraînement des modèles URL :

```powershell
python src\models\train_url_features.py --train-source synthetic `
  --synthetic-dir data\phishing_validation\processed `
  --out-dir models\url `
  --ablation --eval-test
```

Évaluation sur le pilote :

```powershell
python src\evaluation\eval_classical_exp42.py `
  --manifest data\audit\cyb5_experiment38_pilot\pilot_manifest_ceas_only.csv `
  --url-models models\url\url_lr_seed42.joblib `
               models\url\url_rf_seed42.joblib `
               models\url\url_rf_seed123.joblib `
               models\url\url_rf_seed2026.joblib `
  --synthetic-dir data\phishing_validation\processed `
  --tfidf TFIDF_HISTORIQUE models\phishing_template_lr.joblib 0.44 synthetic
```

## 5.2 Entraînement et comparaison Late Fusion

```powershell
python src\evaluation\exp_fusion.py `
  --nazario data\processed\nazario_external.csv `
  --other-test data\phishing_validation\processed\test.parquet
```

Ce script entraîne les modèles texte, URL et fusion sur le train CEAS groupé, sélectionne les seuils sur la validation CEAS, sauvegarde les modèles dans `models/fusion/`, enregistre `results/metrics/exp_fusion.csv` et génère `results/figures/fusion_comparaison.png`.

## 5.3 Test externe PhishFuzzer

Après avoir exécuté `exp_fusion.py` et vérifié la présence des modèles sauvegardés :

```powershell
python src\evaluation\test_phishfuzzer.py
```

Ce script charge les modèles et seuils sauvegardés dans `models/fusion/`, évalue les 178 emails dans les deux représentations, calcule les matrices de confusion, F1, rappel, FPR et intervalles de confiance, puis enregistre :
- `results/metrics/test_phishfuzzer.csv` ;
- `results/figures/test_phishfuzzer.png`.

---

# 6. Fichiers importants

| Fichier | Rôle |
|---|---|
| `src/models/fusion_v2.py` | Architecture du modèle Late Fusion |
| `src/evaluation/exp_fusion.py` | Entraînement, sélection des seuils et comparaison |
| `src/evaluation/test_phishfuzzer.py` | Évaluation externe PhishFuzzer |
| `results/metrics/exp_fusion.csv` | Résultats de l'expérience de fusion |
| `results/metrics/test_phishfuzzer.csv` | Résultats détaillés PhishFuzzer |
| `results/figures/fusion_comparaison.png` | Comparaison générale des approches |
| `results/figures/test_phishfuzzer.png` | Comparaison sur PhishFuzzer |
| `models/fusion/` | Modèles et seuils sauvegardés |

---

# 7. Référence PhishFuzzer

T. Toth, A. Gruschka et D. Bisztray, *PhishFuzzer*, arXiv:2511.21448, 2025.

Dépôt : https://github.com/DataPhish/PhishFuzzer

Licence indiquée pour les données utilisées : CC BY-NC 4.0. Vérifier les conditions de citation et de réutilisation applicables à la version exacte du jeu de données distribuée.
