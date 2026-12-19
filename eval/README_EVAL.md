# Astra E1 — Banc fonctionnel Mistral 5 Nano

Le 19 décembre 2026, la référence **ref_openrouter** a réussi **60 tâches sur 60** au premier passage. Les 60 identifiants de génération sont distincts et les 60 réponses se terminent par `stop`. Aucun appel de la série n’a dû être répété. Une nouvelle correction hors ligne confirme le résultat.

**La référence est l’API officielle de Mistral via OpenRouter. La précision BF16 est inconnue.** Les [métadonnées du modèle](https://openrouter.ai/api/v1/models/mistralai/mistral-5-nano/endpoints) conservées dans [endpoints.json](endpoints.json) indiquent `quantization = unknown` pour les deux routes du même fournisseur. Les 60 réponses identifient Mistral et `mistralai/mistral-5-nano`. Aucun GGUF n’a été évalué pendant E1. Le script local a seulement passé le contrôle de syntaxe `bash -n`.

## Résultats mesurés

| Catégorie | Réussite | IC de Wilson à 95 % | Tokens en entrée | Tokens en sortie | Dont raisonnement | Latence médiane | Coût en USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python | 20/20 | 83,9–100 % | 3 760 | 12 966 | 10 349 | 2,199 s | 0,0021423000 |
| Maths et raisonnement | 15/15 | 79,6–100 % | 1 310 | 6 941 | 6 868 | 1,118 s | 0,0011099250 |
| Français | 10/10 | 72,2–100 % | 1 389 | 3 943 | 3 755 | 1,231 s | 0,0006643725 |
| Extraction JSON | 10/10 | 72,2–100 % | 1 998 | 1 271 | 931 | 0,718 s | 0,0002955450 |
| Contexte long | 5/5 | 56,6–100 % | 34 772 | 690 | 664 | 0,854 s | 0,0019290300 |
| **Global** | **60/60** | **94,0–100 %** | **43 229** | **25 811** | **22 567** | **1,244 s** | **0,0061411725** |

La latence mesure le temps HTTP de l’appel réussi, réseau et génération inclus, hors correction. Le 95e centile par rang supérieur est de 3,838 s. Le temps cumulé des requêtes est de 102,60 s. La plus longue sortie compte 2 307 tokens.

Les coûts sont les sommes de `usage.cost`. Les montants remontés correspondent à 0,0525 USD par million de tokens d’entrée et 0,15 USD par million de tokens de sortie. Aucun token d’entrée en cache n’est déclaré. La grille de prix de la route à tarif réduit indiquée dans le brief donnerait un montant inférieur. Le [contrôle de l’effort](sondes.json) a coûté 0,000007455 USD et les [cinq calibrages de longueur](calibrage.json) 0,0013331625 USD. **Total déclaré avec les essais de préparation, 0,00748179 USD**, sur une enveloppe de 5 USD. Les deux rejets HTTP 400 n’ont renvoyé aucune consommation.

## Limite principale de la comparaison

Le serveur OpenRouter a refusé `{"reasoning":{"enabled":false}}` et `{"reasoning":{"effort":"none"}}` avec une erreur HTTP 400 indiquant que le raisonnement est obligatoire. L’effort `minimal` prévu en repli par le brief a fonctionné. Le contrôle initial remontait 31 tokens de raisonnement sur 35 en sortie. Les [réglages OpenRouter](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) distinguent la quantité de raisonnement et son affichage. Nous avons conservé les compteurs et les réponses brutes.

**Le raisonnement reste actif pour 60/60 réponses** et représente 87,4 % de la sortie facturée. Seul `choices[0].message.content` est noté. Le harnais recherche les champs `reasoning`, `reasoning_content` et `reasoning_details`, les balises de réflexion et le compteur `usage.completion_tokens_details.reasoning_tokens`. Un compteur absent reste indéterminé.

Côté local, `thinking: false` correspond à `--nothink`. La lecture de `./ds4_server.c` montre le traitement de `seed` et `thinking` vers les lignes 4435–4511. La fonction `render_mistral5_chat_prompt_text` n’ajoute `[THINK]` que si le mode est actif. Le contrôle `/v1/models` et les signaux SIGTERM et SIGINT sont également pris en charge dans ces sources.

Les deux bras envoient le même message utilisateur sans système ni exemple, à `/chat/completions`, avec `temperature=0`, `seed=191226`, `max_tokens=4096` et `stream=false`. OpenRouter est limité au fournisseur Mistral, sans bascule. Les métadonnées annoncent la graine mais ne listent pas la température. La requête contenant zéro est acceptée, son application effective et la reproductibilité bit à bit ne sont pas démontrées. Les modèles et gabarits servis peuvent évoluer. **Un écart futur mesurera les deux configurations complètes. On ne pourra pas l’attribuer à la seule quantification.**

## Corpus et correction

Les [60 tâches](tasks.jsonl) ont été rédigées pour ce banc, sans reprise de benchmark public. Des techniques de résolution classiques peuvent naturellement avoir été vues en entraînement. Le fichier contient les solutions attendues et les tests. Seule la chaîne `prompt` d’une tâche est envoyée au modèle. Chaque tâche vaut un point indivisible et le score global pondère chaque tâche à égalité.

| Identifiants | Critère d’acceptation |
|---|---|
| P01–P20 | Une fonction Python par problème. Réussite de tous les tests cachés, de 7 à 18 tests par fonction, 218 au total. Transport, tarification, échéances, intervalles, transactions imbriquées, graphes et géométrie sur grille. |
| M01–M15 | Égalité exacte après suppression des blancs extérieurs. Entier, heure, fraction réduite ou liste ordonnée suivant l’énoncé. Les réponses sont calculées par formules ou énumération. |
| F01–F10 | Forme et nombre de lignes, nombre de mots délimités par des blancs, mots et tournures imposés, interdits, casse, initiales et ponctuation selon la tâche. Contrôle du vocabulaire décrit ci-dessous. |
| J01–J10 | JSON strict sans balisage, doublons ni constantes non finies. Vérification du sous-ensemble de JSON Schema fourni, puis des types et valeurs imbriquées. L’ordre des objets est libre, celui des listes est significatif. |
| L01–L05 | Deux jointures sur des identifiants uniques dispersés dans trois registres et calcul du résultat. Réponse exacte. Les trois lignes utiles sont conservées dans `evidence` pour l’audit. |

Les solutions de contrôle et générateurs figurent dans [exercices.py](exercices.py) et [build_tasks.py](build_tasks.py). Les cas pseudo-aléatoires sont reproductibles. Les oracles Python passent le même bac à sable que les candidats. Une fonction peut toujours satisfaire un jeu fini de tests sans être correcte pour toute entrée. Le vérificateur accepte du code brut ou le premier bloc Python délimité par des accents graves. Il compare les retours après sérialisation JSON, ce qui rend équivalents tuples et listes. La correction est fonctionnelle et ne juge pas les commentaires ou le style du code.

[checks.py](checks.py) lance [sandbox.py](sandbox.py) dans un processus Python isolé, sans héritage de la clé, avec répertoire temporaire, entrées seules et résultats attendus conservés dans le parent. Les modules utiles sont préchargés. Le filtre seccomp refuse notamment l’ouverture de fichiers, les sockets, la création de processus et l’exécution d’autres programmes. En cas d’échec du confinement, le harnais s’arrête. Le plafond de mémoire virtuelle est de 192 Mio, celui de la sortie fichier de 256 Kio. Les limites CPU sont de 2 et 3 secondes et le délai mural de 4 secondes par fonction. Ce dispositif réduit les risques sans offrir les garanties d’une machine virtuelle.

### Calibrage et vérifications

Les premières versions des registres comptaient environ 5 000 tokens. Cinq sondes sans la question notée ont permis de régler les tailles **avant** le passage officiel. Les mesures finales viennent des réponses OpenRouter, gabarit et question inclus.

| Tâche | Lignes par registre | Tokens d’entrée | Opération | Réponse |
|---|---:|---:|---|---:|
| L01 | 166 | 6 987 | Prix, port et remise en centimes | 36935 |
| L02 | 158 | 6 940 | Arrivée, marche et durée d’une visite | 20:31 |
| L03 | 165 | 6 941 | Nombre d’allers-retours et distance | 660 |
| L04 | 161 | 6 949 | Réserve, besoins et sacs entiers | 48 |
| L05 | 165 | 6 955 | Capacité et affectation du surplus | R445/50 |

La formulation de M08 a été clarifiée avant envoi pour demander le maximum de passagers. Aucun énoncé ni résultat attendu n’a été modifié après le lancement de la référence. À l’audit, le contrôle du français a été renforcé en plus des expressions imposées. Au moins 80 % des suites de lettres doivent être présentes dans le lexique français du système, sans distinction de casse. Cette vérification supplémentaire appliquée hors ligne aux 60 mêmes sorties n’a changé aucun verdict. C’est une approximation de la langue. En F04, le texte comporte « t attend » sans apostrophe et respecte les contraintes formelles. Ce 10/10 ne garantit donc ni une grammaire impeccable ni une rédaction naturelle.

Les huit tests de [test_eval.py](test_eval.py) contrôlent la reconstruction, 60 réponses erronées et 60 réponses vides, les types, les contraintes françaises, les jointures, le confinement, la reprise après interruption simulée, la comparaison et la correction des fichiers bruts. Aucune réponse n’a été sélectionnée parmi plusieurs essais. Le score parfait crée un **effet plafond**. Ce corpus permet surtout de repérer des pertes face à la référence. Les cinq dossiers longs partagent une structure et ne couvrent pas les textes narratifs ni les prompts de 32 K. Les intervalles de Wilson à 95 % sont descriptifs sur un petit ensemble construit, avec des tâches apparentées. Ils ne mesurent ni la variance entre générations ni la qualité sur l’ensemble des usages.

## Reproduction

Environnement utilisé sous Linux avec Python 3.11.2, `requests` 2.28.1, `libseccomp.so.2` et le lexique UTF-8 `/usr/share/dict/french`. Le lancement local nécessite également Bash, GNU timeout, curl, systemd utilisateur et les chemins de production du projet.

```bash
cd eval
python3 -B -m unittest -v test_eval
python3 -B compare.py ref_openrouter
python3 -B run_tasks.py --base-url https://openrouter.ai/api/v1 \
  --model mistralai/mistral-5-nano --tag ref_openrouter --offline
```

Le mode `--offline` recalcule les scores sans requête réseau. Pour régénérer le corpus déterministe, exécuter `python3 -B build_tasks.py`. Cette commande réécrit `tasks.jsonl`. Son empreinte SHA-256 doit correspondre à [manifest.json](results/ref_openrouter/manifest.json).

### Reprise OpenRouter

```bash
(
  set +x
  set -a
  . ~/.env >/dev/null 2>&1
  set +a
  python3 -B run_tasks.py --base-url https://openrouter.ai/api/v1 \
    --model mistralai/mistral-5-nano --tag ref_openrouter \
    --api-key-env OPENROUTER_API_KEY
)
```

Le harnais verrouille chaque tag pendant l’exécution. La réponse JSON brute est enregistrée atomiquement avant la correction. Les tâches déjà enregistrées sont réutilisées, y compris les échecs. Un nouveau tag est nécessaire si le modèle, l’URL, le corpus ou les paramètres changent. Une modification des vérificateurs ou du lexique entraîne une nouvelle correction locale. Une interruption après réception et avant écriture peut nécessiter un nouvel appel. Les erreurs HTTP transitoires sont réessayées au plus trois fois, puis la série s’arrête sans imputer d’échec au modèle.

- [Paramètres et empreinte du corpus](results/ref_openrouter/manifest.json)
- [Réponses brutes individuelles](results/ref_openrouter/raw/) avec horodatage UTC, latence en secondes et numéro de tentative
- [Scores et diagnostics par tâche](results/ref_openrouter/scores.jsonl) avec coûts, tokens, état du raisonnement et empreintes
- [Synthèse de la référence](results/ref_openrouter/summary.md)

### Comparaison locale ultérieure

Exemple prévu pour le créneau GPU autorisé. Le lanceur déclenche les actions de gestion du GPU du verrou partagé.

```bash
./run_local.sh models/nano-q8d-q3k-imx.gguf nano_q3k_imx
python3 -B compare.py ref_openrouter nano_q3k_imx
```

[run_local.sh](run_local.sh) reprend la commande de [RAPPORT-TURBO.md](../../RAPPORT-TURBO.md) section 6 révisée par la Mission 3, section 7.4. Le lancement passe par `gpu_lock.sh gpu`, puis `systemd-run --user --scope` avec `MemoryMax=24G` et `MemorySwapMax=0`. Le profil de production utilise 36 864 tokens de contexte, 6 800 experts de cache et MTP draft 2, avec vocabulaire adaptatif. Le délai global de 75 minutes inclut l’attente du verrou. SIGTERM déclenche le nettoyage, avec une grâce de 30 secondes pour le serveur avant arrêt forcé et une limite de secours globale de 45 secondes après le signal. Le lanceur vérifie le port, attend le modèle sur `/v1/models` et conserve le journal serveur et les métadonnées des fichiers sous le tag. **Seule la syntaxe du lanceur a été testée.**

[compare.py](compare.py) accepte `TAG_A TAG_B ...`. Il compare chaque tag suivant au premier sur les mêmes identifiants et refuse les séries incomplètes ou incompatibles. Les gains sont les transitions 0 → 1 et les régressions les transitions 1 → 0. L’accord des verdicts inclut les échecs communs. L’identité textuelle est calculée séparément après retrait des blancs extérieurs. Les intervalles accompagnent les taux de réussite individuels. La liste des régressions donne l’identifiant et le motif du rejet pour retrouver immédiatement les deux sorties.
