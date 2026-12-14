# CYB-5 · Protocole proposé : comparaison descriptive PhishFuzzer anglais

**Version de travail, 14 décembre 2026. Pas d’autorisation d’exécuter.** Wijdane rapporte que le Pr Hamida accepte un volet descriptif à une seule provenance identifiable. Archiver la date, la preuve et la portée de cet accord. Ce volet ne change ni le protocole principal à deux strates ni le protocole espagnol gelé. Il ne remplace pas la comparaison de robustesse au contournement.

## Question et systèmes
Sur les mêmes e-mails anglophones éligibles, comment les détecteurs figés se comparent-ils en F1, fausses alertes et coût par e-mail ? Comparer Qwen 2.5 7B, TF-IDF + régression logistique, Exp42 URL-LR et URL-RF (graines archivées). Exp43 reste une analyse interne distincte ; DistilBERT peut figurer en annexe sans reconfiguration. Aucun réentraînement, recalibrage, changement de seuil, de prompt ou de parseur. En option séparée, une sérialisation bénigne LF/CRLF sur paires strictement équivalentes n’est qu’un test de sensibilité au format.

## Corpus, indépendance et labels
PhishFuzzer commit `2dd52fd` ; [notice épinglée](https://github.com/DataPhish/PhishFuzzer/blob/2dd52fd/ReadME.md), CC BY-NC 4.0, attribution Toth, Gruschka, Bisztray. SHA-256 du JSON `394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765`. Filtre de départ : Source Manual, langue en, Type Phishing/Valid. Exclusion des graines publiques, variantes générées et spam. Les auteurs décrivent des soumissions personnelles et d’entreprise anonymisées ; seule une provenance agrégée est identifiable. Deux avis humains indépendants et aveugles ; tiers arbitre pour désaccords et incertitudes. Rapprocher ensuite les avis avec les classes publiées ; garder l’incertain et le spam hors du binaire. Conserver journaux et ventilation des exclusions en privé. Aucun LLM ne remplace un vote humain. Aucune prédiction, y compris d’un modèle d’annotation, n’est autorisée pendant la phase d’audit.

Fusionner les groupes par égalité textuelle normalisée, Jaccard de trigrammes ≥ 0,80, ou même clé URL stricte entre champs natifs et vues de texte vérifiées. Quarantainer avant revue tout groupe avec une clé complète partagée avec les graines publiques et conserver les cas ambigus en attente. Au plus un représentant par groupe si cette convention est retenue, avec une règle déterministe fixée avant tout score. Voir [l’audit agrégé](AUDIT.md) pour les effectifs provisoires, sans les présenter comme une cohorte finale. Documenter les effectifs, exclusions et le seuil de faisabilité avant une éventuelle exécution. Si une classe est vide ou trop faible, ne pas annoncer une comparaison commune.

## Représentations et isolation
Voir la [proposition d’entrée commune](INPUT_REPRESENTATION.md) et le [guide de revue et d’arbitrage](BLIND_REVIEW_GUIDE.md).
Même message, même label humain et même éligibilité pour chaque système ; les modèles n’observent pas nécessairement les mêmes types de signaux. Documenter explicitement ces différences. L’extracteur Exp42 travaille à l’échelle de l’e-mail sur les caractéristiques agrégées des URL, pas un vote de prédictions par URL. Le champ natif, le texte et l’indicateur de masquage ne sont pas interchangeables. Après double revue, traiter le marqueur `[link]` uniformément, écarter l’émetteur, ne pas découper les cas après résultats. Ne jamais ajouter de liens devinés. La clé canonique est uniquement une clé d’audit ; elle ne remplace pas l’entrée du modèle. Une représentation standardisée à liens inertes modifie certaines des 26 caractéristiques selon le message et a modifié le vecteur de chacun des 141 messages à URL stricte dans le diagnostic : si retenue, la portée du résultat se limite à cette représentation. Ne pas l’assimiler à l’évaluation de liens natifs. Une comparaison fondée sur les caractéristiques originales exigerait une revue spécifique distincte du chemin de données local ; ne pas contourner la protection d’entrées inertes du runner existant.

Avant toute exécution : règle source/masquage documentée, cohorte et scripts verrouillés en privé, labels arbitrés, droit d’usage et portée approuvés, isolation du runtime Linux réel attestée (loopback interne seul, aucune recherche DNS externe ni navigation). Modèles, seuils, code, prompt/parser et environnement épinglés. Les données brutes, identifiants et manifestes ne sortent ni du poste ni vers GitHub. Une analyse texte seule utilise un autre dénominateur et reste séparée.

## Sorties et incertitude
Par modèle et condition : effectif total/par classe, TN/FP/FN/TP, précision, rappel, F1 positif, FPR légitime, latence chaude p50/p95 et coût documentable (temps/CPU, tokens si pertinent ; distinguer chargement initial et matériel), erreurs/abstentions et pertes de couverture. Ne pas noter un échec comme légitime ni supprimer de lignes après examen des résultats. Un score incomplet est non comparable ; signaler une analyse de couverture distincte. Pour les paires, ΔF1 = F1 de référence sur les mêmes paires − F1 de la condition ; intervalle 95 % via bootstrap apparié par groupe ou stratifié par classe si un seul représentant par groupe, avec graine et nombre de tirages fixés avant exécution. Séparer dispersion des graines et incertitude d’échantillonnage. Aucun ajustement après lecture du test.

**Conclusion permise :** comparaison descriptive à une provenance agrégée, sous la représentation retenue et le matériel déclaré. Ni authentification indépendante exhaustive, ni estimation de prévalence, ni preuve d’absence d’exposition de Qwen en préentraînement, ni robustesse réelle au contournement. L’audit actuel ne donne aucun score ni classement.

## Contrat de lancement de la voie anglaise v1

**Décision du 14 décembre :** le benchmark sélectionné est PhishFuzzer anglais à visée descriptive. La sélection du corpus n’est ni un gel des 177 cas à relire ni une autorisation d’inférence. SpearPhishMX v2 reste un travail secondaire de sensibilité à la sérialisation, non exécuté. Cet exécuteur est dédié ; il ne charge pas l’exécuteur espagnol et ne modifie aucune des règles d’admission des autres voies.

La liste complète comporte 8 configurations, soit 18 essais : TF-IDF LR, URL-LR, et Qwen 2.5 7B (une configuration fixe chacune) ; URL-RF et les quatre variantes DistilBERT (original/adapté × seuil fixe/calibré) aux graines 42/123/2026. Les fonctions de `run_common.adapters` sont réutilisées sans altération : même prétraitement d’adaptateur, seuils, ordre et schéma des caractéristiques historiques, prompt et parseur Qwen. La liste, les entrées brutes, les marqueurs de remplacement ou la règle de couverture ne sont pas choisis par le programme. L’exécuteur ne fabrique aucun texte, ne compose pas de message, ne restaure aucun lien et ne contacte aucun hôte externe. Il ne prend en charge que des entrées préparées et révisées inertes ; toute proposition à structure de liens natifs qui échoue à cette condition nécessiterait une décision scientifique et un chemin distinct revu avant usage, pas le contournement d’une règle.

### Entrées privées et décisions requises

Le dossier fourni à `--bundle` est préparé **hors Git**, une fois les revues et décisions terminées. En-têtes CSV stricts dans l’ordre indiqué, UTF-8 :

| Fichier | Contenu du contrat |
|---|---|
| `inventory.csv` | `key,group` : l’ensemble des candidats audités, quarantaine comprise, avec codes opaques et identifiants de groupes attribués avant les scores ; aucune adresse. |
| `manifest.csv` | `key,group,label,review,link_present` : exactement un représentant par groupe retenu ; 0 légitime, 1 phishing ; `independent_agreement` ou `human_adjudicated` ; indication 0/1 du signal URL effectivement présent dans le texte préparé. |
| `exclusions.csv` | `key,group,reason` pour chaque candidat non retenu, avec raison autorisée dans le code (chevauchement historique/public, doublon, spam, incertain, pas de lien exploitable ou autre règle prédéclarée). La quarantaine pour chevauchement bloque le groupe entier. |
| `payload.csv` | `key,condition,representation_id,text,text_sha256` ; une seule chaîne de caractères préparée par message et condition, transmise à tous les adaptateurs ; SHA-256 des octets UTF-8 de cette chaîne. |
| `representation.json` | La décision d’équipe pour `representation_id`, `scope`, `common_exact_text`, `paired_condition`, `coverage_rule`, `minimum_per_class` et `other_exclusion_rule_documented`. Le profil réel doit déclarer `scope: selected_descriptive_english` ; les fixtures de test restent marquées `fictional_fixture`. |
| `cohort-lock.json` | `track: phishfuzzer_english_v1`, booléen `fixture`, objets `files` et `code_sha256` suivant les noms dans `validation.py`. Le verrou relie le protocole, l’exécuteur, la validation et les adaptateurs/métriques, la représentation, la partition des candidats et les octets préparés. |

L’équipe fixe et documente la règle de couverture avant gel. Si `url_required`, tous les cas du comparatif commun doivent présenter un lien lexical inerte reconnu par Exp42. Si l’équipe adopte explicitement `all_rows_declared`, publier la couverture par classe et expliquer que les modèles URL reçoivent le vecteur sans URL des modèles historiques pour ces cas ; ne pas mélanger les deux dénominateurs. Les conditions prises en charge sont `none` (propre seulement) et, uniquement si l’équipe l’autorise, `lf_crlf_format_only` (spécifiquement **sensibilité au format**, sans autre transformation). Les paires sont préparées à l’avance ; le programme vérifie le changement LF vers CRLF, sans autre changement, et ne génère jamais de variante. Une paire n’entre que si la représentation de référence comporte une ligne à convertir. Une condition à une seule classe ne permet pas une comparaison de F1.

Le contrôle des octets ne refait pas l’examen humain : il vérifie des décisions formelles, pas l’authenticité de messages, la complétude historique, ni la qualité de la neutralisation. Le contrôle élémentaire d’inertie est complémentaire à la revue et à l’isolation du système d’exploitation. Avant ouverture du verrou, l’équipe vérifie notamment l’absence de données identifiantes et de destinations actives, l’assemblage uniforme des marqueurs et signaux URL et la règle de sélection d’un représentant, sans consulter de prédictions.

### Commandes proposées (lancement réel interdit tant que les conditions persistent)

Les seuls tests réalisés pour cette préparation inventent les messages et refusent imports d’adaptateurs ou appels réseau côté test CLI. Lancer ces tests factices depuis le dépôt :

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s benchmark_next -p test_phishfuzzer_english_validation.py -v
```

Après préparation du paquet privé, contrôle de format/intégrité **sans inférence**, sans registre ni accès réseau :

```bash
python -B benchmark_next/run_phishfuzzer_english.py --validate-only --bundle "$PRIVATE_BUNDLE"
```

Un futur lancement réel exige deux contrôles indépendants :

1. Une décision écrite de portée exacte, associée au SHA-256 de la preuve originale, au verrou de cohorte, au registre privé des modèles et au constat d’isolation. L’opérateur reçoit le SHA-256 attendu du dossier d’autorisation **par le canal de revue**, pas d’un calcul automatique effectué sur un fichier non vérifié. Le script vérifie l’intégrité binaire des preuves, pas la signature ou l’autorité de la personne ; leur vérification et la garde des fichiers restent une responsabilité de l’équipe.
2. Avant la commande, contrôler de l’extérieur les paramètres du conteneur effectivement utilisé (dont image Linux/amd64 épinglée, réseau `none`, utilisateur non-root, capacités supprimées, `no-new-privileges`, pas de socket host/Docker, entrées/modèles/code en lecture seule et sortie agrégée séparée). Rayane consigne en privé l’identité de l’image et, depuis le **même** conteneur, l’identifiant de l’espace de noms réseau (`readlink /proc/self/ns/net`), le boot ID et les observations d’isolement, sans inférence. Le script vérifie ensuite la fraîcheur (4 h), ces identifiants, l’interface `lo` seule, les routes locales, l’écoute d’Ollama sur `127.0.0.1:11434` seule à ce port, l’absence de proxy, les montages et les privilèges. La preuve d’image et la portée d’autorisations demeurent des contrôles externes ; un conteneur redémarré requiert un nouveau constat.

Structure de l’autorisation privée : `track`, `decision: execute_frozen_descriptive_protocol`, `allow_inference: true`, `cohort_lock_sha256`, `registry_sha256`, `written_evidence_sha256`, `isolation_sha256`, `approved_at_utc` (UTC `YYYY-MM-DDTHH:MM:SSZ`) et les cinq booléens de revue définis dans `validation.py`. Structure du constat : `track`, `verified_at_utc`, `namespace_id`, `boot_id`, `image_ref` (SHA-256 complet) et les quatre booléens d’observation attendus par `verify_isolation`. Aucun de ces fichiers, ni script d’autogénération d’un accord, ne fait partie du dépôt.

```bash
# À utiliser uniquement après les validations et l'autorisation écrite ci-dessus.
python -B benchmark_next/run_phishfuzzer_english.py --execute \
  --bundle "$PRIVATE_BUNDLE" --project "$PRIVATE_PROJECT" --registry "$PRIVATE_REGISTRY" \
  --authorization "$REVIEWED_AUTH" --authorization-sha256 "$REVIEWED_AUTH_SHA256" \
  --evidence "$WRITTEN_APPROVAL" --isolation "$VERIFIED_ISOLATION" --out "$FRESH_AGGREGATE_JSON"
```

### Format partagé des résultats

Une sortie JSON (nouveau fichier, jamais écrasé), schema `cyb5_english_aggregate_v1`. `cohort_counts` expose les effectifs et exclusions agrégés ; `trials` expose système/graine/condition, effectifs par classe, TN/FP/FN/TP, F1, précision, rappel, FPR, p50/p95/moyenne de latence et effectif chronométré, échecs et statuts de réponse, ainsi que les tokens Qwen. Coût technique observé : latence et tokens ; pas de tarif simulé ni de mesure énergétique. L’initialisation et l’échauffement sont documentés séparément ; les deux variantes d’un même checkpoint DistilBERT partagent une inférence et sa durée. La politique binaire de repli Qwen pour une sortie de parseur invalide est conservée et comptée séparément. Les échecs techniques ne deviennent jamais des prédictions ; matrice partielle explicitement identifiée, métriques de décision nulles et comparaison non classable. Codes de sortie : 0 validation/succès, 2 refus ou pièces incomplètes, 3 exécution autorisée avec panne technique et rapport incomplet. Pas de fichier de résultats si une condition d’admission est refusée. `statistics_across_seeds` sépare l’écart-type des graines. `intervals` donne les intervalles bootstrap à 95 % (graine 42, 1 000 tirages stratifiés par classe, un représentant par groupe) pour conditions comparables et complètes, sous la règle existante de taille minimale. Pour la variante optionnelle, `clean_on_same_pairs` et `f1_degradation` ne changent pas le dénominateur. Aucune ligne, texte, réponse de modèle, empreinte privée ou identité de groupe n’est exportée.
