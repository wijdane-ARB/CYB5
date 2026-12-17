# Détection du phishing par email — Texte, URLs et Late Fusion

## 1. Présentation du projet

Ce projet étudie la détection des emails de phishing en combinant deux sources d'information complémentaires :

- **Le contenu de l'email** : sujet et corps du message, analysés par un modèle TF-IDF et une régression logistique.
- **Les URLs présentes dans l'email** : analysées par un modèle dédié qui exploite des caractéristiques extraites des liens.

L'objectif est de comparer quatre stratégies : **texte seul**, **URL seule**, **Late Fusion** et **Fusion OU URL**. Les expériences comprennent une évaluation interne sur CEAS, une évaluation sur un jeu de test supplémentaire et un test externe sur PhishFuzzer.

---

## 2. Données et protocole expérimental

### 2.1 Entraînement et validation

Les modèles sont entraînés à partir du split CEAS groupé :

| Sous-ensemble | Utilisation |
|---|---|
| `ceas_group:train` | Entraînement des modèles |
| `ceas_group:validation` | Sélection des seuils |
| `ceas_group:test` | Évaluation interne |

Les seuils sont choisis sur la validation avec la règle `max_recall_at_fpr` et une contrainte cible `max_fpr = 0.05`. Les seuils sauvegardés sont ensuite réutilisés sur les jeux de test externes, sans réglage sur ces jeux.

Pour la fusion, les probabilités des modèles de base utilisées pour entraîner le méta-classifieur sont produites en **Out-of-Fold (OOF)**. Lorsque les groupes sont fournis, la validation croisée utilise `StratifiedGroupKFold`. Les groupes sont construits à partir du domaine de la première URL extraite ; les emails sans URL reçoivent un identifiant individuel.

### 2.2 Jeux d'évaluation

Trois évaluations sont rapportées :

1. **CEAS test** : évaluation interne sur le test du split CEAS groupé.
2. **Autre test** : évaluation sur `data/phishing_validation/processed/test.parquet`.
3. **PhishFuzzer** : test externe sur 178 emails anglais, dont 91 phishing et 87 légitimes.

Le jeu Nazario est également utilisé dans `exp_fusion.py`. Pour ce jeu, le script présenté ici calcule la proportion d'emails prédits comme phishing ; cette mesure est un taux de prédiction et non un rappel, car elle ne compare pas les prédictions aux labels.

---

## 3. Modèles comparés

### 3.1 Texte seul

Le modèle texte utilise un pipeline composé de :

1. Masquage des URLs dans le texte ;
2. Vectorisation TF-IDF avec unigrammes et bigrammes ;
3. Régression logistique.

Le masquage vise à éviter que le modèle texte apprenne directement les caractéristiques des URLs, afin de distinguer le signal lexical du signal provenant des liens.

### 3.2 URL seule

Le modèle URL utilise `make_model_v2` depuis `url_models_v2.py`. Dans les expériences rapportées, le modèle URL utilisé par défaut est `ens`.

Il prédit à partir des caractéristiques extraites des URLs présentes dans l'email. Lorsqu'aucune URL n'est détectée, le modèle ne dispose pas d'information URL exploitable.

### 3.3 Late Fusion texte + URL

La fusion combine les probabilités fournies par les deux modèles de base. Le méta-classifieur reçoit trois caractéristiques :

\[
z = [\operatorname{logit}(p_{\text{text}}),
h \times \operatorname{logit}(p_{\text{URL}}), h]
\]

avec :

- \(p_{\text{text}}\) : probabilité de phishing prédite par le modèle texte ;
- \(p_{\text{URL}}\) : probabilité de phishing prédite par le modèle URL ;
- \(h=1\) si une URL est détectée, et \(h=0\) sinon ;
- \(\operatorname{logit}(p)=\log(p/(1-p))\).

Lorsque l'email ne contient pas d'URL détectée, la contribution URL est neutralisée. Le modèle de fusion peut donc continuer à exploiter le contenu textuel du message.

Le méta-classifieur est une régression logistique entraînée sur les prédictions OOF. Les modèles de base sont ensuite réentraînés sur l'ensemble du train.

### 3.4 Fusion OU URL

Cette stratégie applique une règle de décision : un email est signalé si le modèle de fusion **ou** le modèle URL seul le classe comme phishing.

Il ne s'agit pas d'un quatrième modèle entraîné indépendamment, mais d'une combinaison logique des deux décisions binaires.

---

## 4. Résultats de l'expérience de fusion

### 4.1 Résultats sur CEAS et le jeu de test supplémentaire

Résultats obtenus avec `src/evaluation/exp_fusion.py` :

| Modèle | CEAS F1 | CEAS rappel | CEAS FPR | Autre F1 | Autre rappel | Autre FPR |
|---|---:|---:|---:|---:|---:|---:|
| Texte | 0,985 | 0,999 | 0,028 | 0,688 | 1,000 | 0,917 |
| URL | 0,772 | 0,633 | 0,007 | 0,000 | 0,000 | 0,000 |
| Fusion | 0,986 | 0,997 | 0,025 | 0,715 | 1,000 | 0,809 |
| Fusion OU URL | 0,983 | 0,997 | 0,032 | 0,715 | 1,000 | 0,809 |

Le jeu « Autre » correspond à `data/phishing_validation/processed/test.parquet`.

**Analyse :**

- Sur le test CEAS, les résultats du texte seul et de la fusion sont très proches. La fusion atteint un F1 de 0,986 contre 0,985 pour le texte seul, mais son rappel est légèrement inférieur.
- Le modèle URL seul obtient un FPR faible sur CEAS (0,007), mais son rappel est inférieur à celui du texte et de la fusion.
- Sur le jeu « Autre », texte et fusion atteignent un rappel de 1,000, mais avec des FPR très élevés : 0,917 pour le texte et 0,809 pour la fusion.
- La fusion réduit donc le FPR par rapport au texte seul sur ce jeu, mais le niveau de faux positifs reste trop important pour conclure à une utilisation opérationnelle fiable.

La figure `results/figures/fusion_comparaison.png` présente la comparaison des approches et le test de conflit synthétique décrit dans le script. Ce dernier ajoute une URL issue de Nazario à des emails légitimes CEAS initialement sans URL. Il s'agit d'un test artificiel de comportement, et non d'un scénario réel collecté.

### 4.2 Résultats sur Nazario

Le script rapporte les proportions suivantes d'emails prédits comme phishing :

| Modèle | Proportion prédite phishing |
|---|---:|
| Texte | 0,608 |
| URL | 0,007 |
| Fusion | 0,508 |
| Fusion OU URL | 0,510 |

Ces valeurs ne sont pas des mesures de rappel ou de F1. Elles indiquent uniquement la proportion de prédictions positives sur les emails fournis. Elles ne permettent donc pas, à elles seules, de comparer la qualité de détection sur Nazario.

---

## 5. Évaluation externe sur PhishFuzzer

### 5.1 Constitution du sous-ensemble

Le script `src/evaluation/test_phishfuzzer.py` utilise le fichier :

`data/external/phishfuzzer/PhishFuzzer_emails_original_seed_v1.json`

Les emails sont filtrés selon les critères suivants :

- `Source = Manual` ;
- `Language = en` ;
- `Type` égal à `Phishing` ou `Valid`.

Le sous-ensemble utilisé contient **178 emails anglais** :

- 91 emails phishing ;
- 87 emails légitimes.

Le script indique la source suivante : Toth, Gruschka et Bisztray, *PhishFuzzer*, arXiv:2511.21448. La licence indiquée est CC BY-NC 4.0.

Le script rapporte un recouvrement nul avec `ceas_clean.csv` et `nazario_external.csv` selon un contrôle fondé sur le préfixe normalisé de 200 caractères du corps, pour 173 clés comparables. Ce contrôle ne permet toutefois pas d'exclure tous les doublons proches.

### 5.2 Deux représentations des mêmes emails

Le test compare deux versions des mêmes 178 emails :

- **`corps`** : sujet et corps du message, après suppression des marqueurs littéraux `[link]` ;
- **`avec_liens`** : même sujet et même corps, avec les URLs du champ `URL` ajoutées à la fin du texte, sauf si l'URL est déjà présente dans le corps.

Les liens ne sont jamais ouverts.

Nombre d'emails dans lesquels `extract_urls` détecte au moins une URL :

| Représentation | Phishing avec URL | Légitimes avec URL |
|---|---:|---:|
| `corps` | 7 | 29 |
| `avec_liens` | 72 | 77 |

La suppression de `[link]` ne garantit donc pas que toutes les URLs soient absentes de la représentation `corps`.

### 5.3 Résultats détaillés

Les modèles et seuils sauvegardés par `exp_fusion.py` sont réutilisés. Aucun entraînement ni réglage de seuil n'est effectué sur PhishFuzzer.

| Représentation | Modèle | TP | FN | FP | TN | F1 | Rappel | FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| corps | Texte | 64 | 27 | 36 | 51 | 0,670 | 0,703 | 0,414 |
| corps | URL | 0 | 91 | 0 | 87 | 0,000 | 0,000 | 0,000 |
| corps | Fusion | 56 | 35 | 28 | 59 | 0,640 | 0,615 | 0,322 |
| corps | Fusion OU URL | 56 | 35 | 28 | 59 | 0,640 | 0,615 | 0,322 |
| avec_liens | Texte | 66 | 25 | 36 | 51 | 0,684 | 0,725 | 0,414 |
| avec_liens | URL | 6 | 85 | 0 | 87 | 0,124 | 0,066 | 0,000 |
| avec_liens | Fusion | 67 | 24 | 38 | 49 | 0,684 | 0,736 | 0,437 |
| avec_liens | Fusion OU URL | 68 | 23 | 38 | 49 | 0,690 | 0,747 | 0,437 |

Les intervalles de confiance à 95 % calculés par la méthode de Wilson sont disponibles dans `results/metrics/test_phishfuzzer.csv`.

### 5.4 Interprétation

Sur la représentation `avec_liens` :

- **Texte seul** détecte 66 emails phishing sur 91 : rappel de 72,5 %, avec un FPR de 41,4 %.
- **URL seule** détecte 6 emails phishing sur 91 : rappel de 6,6 %, sans faux positif observé dans cet échantillon.
- **Fusion** détecte 67 emails phishing sur 91 : rappel de 73,6 %, mais son FPR atteint 43,7 %.
- **Fusion OU URL** détecte 68 emails phishing sur 91 : rappel de 74,7 %, avec un FPR de 43,7 %.

La fusion gagne un email phishing par rapport au texte seul, mais produit deux faux positifs supplémentaires. La règle Fusion OU URL gagne deux détections supplémentaires, tout en conservant 38 faux positifs. Les gains de rappel sont donc modestes et s'accompagnent d'une hausse du FPR.

Le faible rappel du modèle URL suggère que les caractéristiques URL apprises sur CEAS se transfèrent difficilement à cet échantillon PhishFuzzer. Il faut encore vérifier si cette difficulté vient d'un décalage de distribution, de l'extraction des URLs ou de leur représentation.

**Vérification à effectuer :** les prédictions du modèle texte changent entre `corps` et `avec_liens` (64 puis 66 vrais positifs), alors que le pipeline texte masque les URLs. Si les URLs ajoutées étaient toutes reconnues puis masquées de façon identique, les entrées du modèle texte devraient rester identiques. Il faut donc comparer les textes après `MaskUrls` dans les deux versions avant d'attribuer les différences à l'ajout des liens.

La figure `results/figures/test_phishfuzzer.png` compare le rappel et le FPR des quatre stratégies dans les deux représentations.

---

## 6. Figures à intégrer dans le rapport ou l'article

Les deux figures principales générées par les scripts sont :

1. **`results/figures/fusion_comparaison.png`** — comparaison des modèles texte, URL, fusion et fusion OU URL dans l'expérience générale ;
2. **`results/figures/test_phishfuzzer.png`** — comparaison du rappel et du FPR sur PhishFuzzer, pour les représentations `corps` et `avec_liens`.

Ces deux figures doivent être interprétées avec les tableaux de métriques correspondants. La figure seule ne montre ni la taille des sous-ensembles ni les intervalles de confiance.

---

## 7. Limites et travaux à poursuivre

Les résultats doivent être interprétés en tenant compte des limites suivantes :

1. **Taille du test externe :** le sous-ensemble PhishFuzzer contient 178 emails seulement. Les métriques peuvent varier sensiblement avec quelques exemples.
2. **Représentation des liens :** dans `avec_liens`, les URLs du champ `URL` sont ajoutées à la fin du texte. Cette opération ne reconstitue pas la structure HTML/MIME originale, les ancres ni la position des liens.
3. **Masquage des URLs :** la suppression du marqueur `[link]` ne garantit pas l'absence de liens dans le corps. La cohérence du masquage entre les deux représentations doit être contrôlée.
4. **Généralisation :** les FPR élevés sur le jeu de test supplémentaire et sur PhishFuzzer montrent que les seuils sélectionnés sur CEAS ne garantissent pas le même comportement sur d'autres corpus.
5. **Doublons :** les contrôles effectués ne remplacent pas un audit complet des doublons proches.
6. **Comparaison statistique :** les écarts de rappel entre texte et fusion sont faibles. Une comparaison appariée sur les mêmes emails est nécessaire avant de conclure à une supériorité.
7. **Test de conflit :** l'ajout d'une URL Nazario à des emails légitimes CEAS est un test synthétique, pas un scénario naturellement collecté.
8. **Seuils et domaine :** les seuils sont choisis sur CEAS validation. Une calibration spécifique sur un jeu externe ne doit pas être faite en utilisant le jeu de test final.

### Travaux futurs

- Vérifier le masquage effectif des URLs dans les deux représentations PhishFuzzer.
- Auditer l'extraction et la normalisation des URLs sur les données externes.
- Étudier le décalage de distribution entre CEAS et PhishFuzzer.
- Évaluer les modèles sur un corpus externe plus large et plus diversifié.
- Examiner les erreurs FP et FN afin d'identifier les types d'emails les plus difficiles.
- Comparer les modèles avec une analyse statistique appariée.

---

## 8. Reproduction des expériences

Exécuter les commandes depuis la racine du dépôt, dans l'environnement Python du projet.

### 8.1 Entraînement et comparaison de la fusion

```powershell
python src\evaluation\exp_fusion.py `
  --nazario data\processed\nazario_external.csv `
  --other-test data\phishing_validation\processed\test.parquet
```

Ce script :
- entraîne les modèles texte, URL et fusion sur le train CEAS groupé ;
- sélectionne les seuils sur la validation CEAS ;
- sauvegarde les modèles et seuils dans `models/fusion/` ;
- enregistre les métriques dans `results/metrics/exp_fusion.csv` ;
- génère `results/figures/fusion_comparaison.png`.

### 8.2 Test externe PhishFuzzer

Après l'exécution de `exp_fusion.py` et la vérification des modèles sauvegardés :

```powershell
python src\evaluation\test_phishfuzzer.py
```

Ce script :
- charge les modèles et seuils depuis `models/fusion/` ;
- évalue les 178 emails dans les deux représentations ;
- calcule les matrices de confusion, F1, rappel, FPR et intervalles de confiance ;
- enregistre `results/metrics/test_phishfuzzer.csv` ;
- génère `results/figures/test_phishfuzzer.png`.

---

## 9. Fichiers principaux

| Fichier | Rôle |
|---|---|
| `src/models/fusion_v2.py` | Implémentation du modèle Late Fusion |
| `src/evaluation/exp_fusion.py` | Entraînement, sélection des seuils et comparaison des stratégies |
| `src/evaluation/test_phishfuzzer.py` | Évaluation externe sur PhishFuzzer |
| `src/models/url_models_v2.py` | Construction des modèles URL |
| `src/models/url_features.py` | Extraction et transformation des caractéristiques URL |
| `results/metrics/exp_fusion.csv` | Métriques de l'expérience générale |
| `results/metrics/test_phishfuzzer.csv` | Métriques détaillées de PhishFuzzer |
| `results/figures/fusion_comparaison.png` | Figure de comparaison générale |
| `results/figures/test_phishfuzzer.png` | Figure de l'évaluation PhishFuzzer |
| `models/fusion/` | Modèles entraînés et seuils sauvegardés |

---

## 10. Référence PhishFuzzer

T. Toth, A. Gruschka et D. Bisztray, *PhishFuzzer*, arXiv:2511.21448, 2025.

Dépôt : https://github.com/DataPhish/PhishFuzzer

Licence indiquée pour les données utilisées : CC BY-NC 4.0. Vérifier les conditions de citation et de réutilisation applicables à la version exacte du jeu de données distribuée.
