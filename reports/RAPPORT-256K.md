# Mistral 5 Nano sur ds4 · Rappel à 256K

19 décembre 2026 · RTX 3090 · branche locale `jarvis/m5-mtp` · modèle `nano-q8d-q3k-opt.gguf`

Le modèle corrigé rend exactement **`ORNITHORYNQUE-4729`** sur le texte original de 891 785 octets, en MTP d2 comme sans MTP. Le découpage Tekken des nombres à l’entrée explique la régression. Le test `3b81d22`, le correctif `e909557` et le rejeu de tokens `3f375ae` sont locaux.

## Débits mesurés après correction

Contexte alloué de 262 144 tokens, 6 500 emplacements, shadow 0, vocabulaire de brouillon de 98 304, température 0. Les deux débits de chaque mode sont en tokens/s. Le témoin sans MTP utilise la boucle de session. Les noms renvoient à [summary.txt](work/astra256/summary.txt) et aux fichiers de même préfixe.

| Cas | Entrée réelle | Bloc | Gén. d2 | Prérempl. d2 | Gén. sans MTP | Prérempl. sans MTP | Mot de passe | Mesures d2 et d0 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 256K | 242 518 | 512 | 39,57 | 1 071,76 | 55,65 | 1 091,77 | Réponse exacte en 8 tokens | fix512, fix512off |
| 32K | 30 284 | 2 048 | 106,20 | 2 709,15 | 92,07 | 2 818,14 | Première mention exacte | q32, q32off |
| 8K | 7 490 | 2 048 | 108,60 | 2 294,42 | 95,89 | 2 539,51 | Première mention exacte | q8, q8off |
| Court | 35 | 512 | 123,96 | 37,98 | 92,86 | 55,11 | Sans objet, fonction Python | short, shortoff |

À 8K et 32K, la génération s’interrompt à 256 tokens dans le raisonnement. La première mention correcte ne valide donc pas la réponse finale. Sur les quatre paires, les 776 identifiants générés et les 3 648 octets sont identiques avec et sans MTP ([parity.txt](work/astra256/parity.txt)). Le petit nombre de tokens à 256K rend le débit sensible aux coûts de démarrage.

## Choix du bloc

Je retiens **2 048** pour maximiser le préremplissage sous la limite systemd de 24 Gio, avec 6 500 emplacements. À 256K, le test corrigé à deux mots (`double2048`, 242 557 tokens) donne 1 653,25 en préremplissage et 49,96 en génération sur 15 tokens. Les deux lignes sont exactes, y compris `CAPUCINE-6813` placé à mi-parcours. Pics de 23 295 Mio en RSS, 23 644 Mio pour le cgroup et 24 540 Mio en VRAM. La marge en VRAM est d’environ 36 Mio. Sur le texte original, le relevé `opt2048` à 1 657,10 précède le correctif. Le tableau conserve donc la comparaison corrigée disponible à 512.

À 32K, `t2048v64q32` atteint 2 788,91 en préremplissage et 105,51 en génération. À 8K, `fast8a` donne 2 586,03 et 108,42. Les blocs de 512 avec 6 650 emplacements et 192 copies épinglées donnent 112,81 en génération à 8K, mais le préremplissage tombe à 1 170,42. Le retour simultané à 116 en génération et 2 500 en préremplissage à 8K reste à démontrer.

## Origine de la régression

Le GGUF annonce `tokenizer.ggml.pre=tekken`. Le modèle source fournit le motif v15 dans [tekken.json](/srv/ia/modeles/nemochonk-src/tekken.json). Sa branche numérique découpe une suite de caractères Unicode de catégorie N en groupes de trois alignés à droite. Avant le correctif, `bpe_tokenize_text` envoyait Mistral 5 dans le découpage de Qwen, qui forme une pièce par chiffre. Le BPE ne peut jamais fusionner deux pièces distinctes.

| Texte entrant | Pièces pour les chiffres | Identifiants |
|---|---|---|
| `4729`, avant | `4` · `7` · `2` · `9` | 1052, 1055, 1050, 1057 |
| `4729`, Tekken et après | `4` · `729` | 1052, 36651 |

L'ancien découpage prive le modèle du token `729` à recopier et favorise une hésitation entre plusieurs représentations du nombre. L'anomalie de découpage existe avant les optimisations CUDA. Son effet sur la réponse dépend des poids et de la taille des blocs. Le contrôle `v256b` change seulement le GGUF et réussit avec imx. Sur opt, passer à 2 048 suffit aussi à faire basculer le choix glouton sur ce texte. Ces observations expliquent pourquoi la régression n'était pas systématique. Elles ne prouvent aucun débordement à 131 072.

Le commit local `e909557` ajoute `tekken_emit_number` dans [ds4.c](./ds4.c). Il compte une fois la suite numérique, émet le premier groupe de un à trois caractères puis les triplets. La modification est limitée à Mistral 5. Les poids, les noyaux CUDA, le top-k, l'échantillonnage et les octets générés restent sous le contrôle du modèle. Aucune substitution Unicode en sortie. Le GGUF opt et `FINAL_MODEL.txt` sont conservés.

Le test de régression `3b81d22` dans [tests/test_mistral5_parity.py](./tests/test_mistral5_parity.py) ajoute des pièces numériques concurrentes au petit vocabulaire synthétique. Il échoue avant et passe après, y compris les zéros initiaux, séparateurs et chiffres multi-octets (`mini.orig`, `mini.fix`). La conversion synthétique, le gabarit de dialogue et la génération CPU passent également. Les binaires CLI et serveur ont été reconstruits avec `make CUDA_ARCH=sm_86 ds4 ds4-server` (`build.log`).

Contrôle indépendant par `tiktoken` avec le motif et les rangs du fichier source (`check.py`, `initial.tokens`, `fixed.tokens`, `fuzz.log`). Les identifiants du texte brut coïncident sur m256k, q8k, q32k, les 31 prompts admissibles et 312 suites numériques (54 847 tokens). La CLI ajoute dix tokens de gabarit pour ces prompts. Le correctif cible les nombres. Le texte de code `long3`, hors protocole (> 8 192 tokens), présente encore un écart distinct à la frontière entre deux sauts de ligne et une barre oblique.

## Comment le choix glouton bascule

Chaque ligne utilise le texte long original et un contexte déclaré de 262 144 tokens. Les sondes de probabilités sont des décodages gloutons sans MTP (`--dump-logprobs`). La colonne p(729) donne la probabilité du token 36651 juste après le premier chiffre `4`, au pas 7 à partir de zéro, et les suffixes indiquent les caractères effectivement générés.

| Binaire, poids et réglages | Tokens d'entrée | p(729) | Suffixe | Trace |
|---|---:|---:|---|---|
| Avant, opt, 512, MTP d2 | 242 611 | — | 47₂9 | `v256/s6500-256k` |
| Avant, imx, 512, MTP d2 | 242 611 | — | 4729 | `v256b/imx-256k` |
| Avant, opt, 2 048, MTP d2 | 242 611 | — | 4729 | `opt2048` |
| Avant, opt, 512, sans MTP | 242 611 | 47,25 % | 47₂9 | `opt512off`, `old512lp` |
| Idem, désactivation groupée de cinq optimisations | 242 611 | 40,57 % | 47₂9 | `dec512lp` |
| Idem au témoin, KV FP16 et indexeur FP32, 5 900 emplacements | 242 611 | 25,72 % | 47₂9 | `precise512lp` |
| Tekken numérique uniquement sur le mot initial | 242 609 | > 99,9999 % | 4729 | `prefix512lp` |
| Tekken numérique uniquement sur le reste du texte | 242 520 | 78,94 % | 4729 | `body512lp` |
| Après, opt, 512, FP8, sans MTP | 242 518 | > 99,9999 % | 4729 | `fix512lp`, `fix512off` |
| Après, opt, 512, FP8, MTP d2 | 242 518 | — | 4729 | `fix512` |

Dans le témoin, `7` gagne à 52,52 % contre 47,25 % pour `729`. À l'étape suivante, `₂` (U+2082) gagne à 36,61 % contre 29,38 % pour `2` et 16,96 % pour `２`. L'indice est bien un token choisi par le modèle, ID 7245. La désactivation groupée utilise `DS4_M5_NO_ATTN_DEC_TC`, `DS4_M5_NO_DSA_MULTI`, `DS4_M5_TOPK_OLD`, `DS4_M5_NO_GDP_WARP` et `DS4_M5_NO_ROUTER_WARP`. Les deux changements de précision ont été testés ensemble avec moins d'emplacements pour tenir en VRAM. Ces essais excluent la nécessité du MTP ou du FP8 pour reproduire le défaut. Ils ne mesurent pas la contribution isolée de chaque noyau.

L'expérience croisée `freeze.py` / `cross.sh` remplace seulement les IDs 1055, 1050, 1057 par 36651 à l'index 30, ou fait l'inverse dans le texte retokenisé. On vérifie les 891 785 octets du texte original après décodage de chaque variante (`cross-verify.txt`). La taille des blocs et les poids sont inchangés. Le reste du contexte suffit parfois à déplacer la décision, mais le mot lui-même encodé selon Tekken rend la préférence pour `729` presque certaine dans les deux cas. Voir `scores.txt` et les six JSON correspondants.

## Qualité à 8K et moins

**À entrées et continuations identiques, la KLD FP64 est inchangée sur la totalité du jeu de contrôle.** Le diagnostic CLI du commit `3f375ae` permet de lire des identifiants complets, gabarit inclus, dans la première colonne de `DS4_LOGPROBS_BATCH` avec `DS4_LOGPROBS_BATCH_IDS=1`. Il vérifie la plage des identifiants. Le test CPU compare le JSON du chemin texte à celui du rejeu et contrôle le rejet d'un identifiant invalide. Ce mode reste désactivé en génération normale.

Les 31 entrées archivées sont reconstruites avec `--dump-tokens` de l'ancien binaire. Les 160 tokens suivants de chaque prompt sont imposés par la référence de `work/q3plus/logits/bf16_json/`. `gguf-tools/m5_exact_kld.py` et sa bibliothèque C calculent KL(BF16 ∥ opt) sur la totalité des 262 144 logits par position, accumulée en FP64 sur les dumps au format FP16 décalé par le maximum. Les **31 fichiers binaires opt sont identiques octet pour octet** à ceux de `q3k_gptaq`. Contrôle opt en décodage sans spéculation, contexte de 8 192 tokens, blocs de 2 048, 6 800 emplacements. Voir `freeze.py`, `replay.sh`, `frozen_kld.sh`, `frozen.log` et `frozen/kld.json`.

| Comparaison | Positions | KLD moyenne avant → après | Top-1 avant → après |
|---|---:|---:|---:|
| 31 prompts, IDs et BF16 archivés | 4 960 | 0,03618739327821424 → 0,03618739327821424 | 93,95 % → 93,95 % |
| 19 textes dont les IDs ne changent pas | 3 040 | 0,043347 → 0,043347 | 92,80 % → 92,80 % |
| 12 textes redécoupés et BF16 recalculé | 1 920 | 0,024851 → 0,029852 | 95,78 % → 94,27 % |
| Ensemble des 31 textes, chaque version avec son propre BF16 | 4 960 | 0,036187 → 0,038123 | 93,95 % → 93,37 % |

**Limite sur les mêmes textes.** Les 12 découpages modifiés imposent de régénérer les références correspondantes, avec le même GGUF BF16 dense + experts MXFP4 et KV/indexeur FP32. Sur l'ensemble des textes, la moyenne augmente de 0,001936 et l'accord top-1 baisse de 0,58 point. Les trajectoires BF16 changent elles-mêmes. Par exemple, leurs premières mentions sur `long1` et `long2` passent respectivement de `47₂9` et `88₃1` à `4729` et `8831`, puis le modèle passe au résumé. Les KLD de ces deux suites différentes augmentent de 0,01562 à 0,03940 et de 0,01013 à 0,05678. Ce second protocole ne permet pas de conclure à une qualité inchangée pour toutes les tâches. Les 19 fichiers opt comparables sont également identiques en entrée texte normale. Preuves dans `qual-meta.txt`, `quality/{same,changed,all}-{before,after}.json`, `quality/bf16-*.json` et `kld.log`.

L'évaluation BF16, distincte du modèle livré, a utilisé le streaming disque sans tier RAM. Le cache de pages a atteint la limite du cgroup (pic rapporté de 24 576,25 Mio, limite configurée de 24 576 Mio, RSS de 1 975,78 Mio). Aucun OOM ni swap. Les pics de fonctionnement d'opt sont détaillés séparément.

## Protocole et traces

Les essais locaux sont dans `models/work/astra256/`. Pour chaque essai, le nom de la ligne dans `summary.txt` donne les fichiers `.err` (nombre de tokens et chronométrage interne), `.out` (sortie brute), `.ids` (IDs générés) et `.mem` (secondes, mémoire courante du cgroup, VRAM en Mio, puis pics et compteurs OOM). Les sondes de logits produisent un fichier `.json`. Les valeurs « avant » viennent de `<local>` et le contrôle imx de `v256b/`. Les prompts sont les fichiers originaux de `work/ctx/` et le court est la demande de fonction Python de `v256/run.sh`.

Le modèle retenu est `nano-q8d-q3k-opt.gguf` sur RTX 3090, avec 6 500 emplacements d'experts, SSD streaming, tier RAM, shadow désactivé, KV et indexeur FP8, température 0, `--nothink` et MTP de profondeur 2 sauf contrôle signalé. Le contexte est de 262 144 tokens pour toutes les mesures de rappel et de vitesse. C'est une capacité. Le texte effectivement traité est plus court. Les débits viennent du chronomètre de la CLI et excluent le chargement du modèle. La génération du mot seul est très courte et particulièrement sensible aux coûts fixes.

Chaque série GPU passe par `work/gpu_lock.sh gpu`, après vérification de la fin de `v256b`. Le lanceur `launch.sh` limite la durée de la série. `series.sh` arrête les conteneurs actifs ciblés, en mémorise les noms, installe la restauration par trap et exige au moins 30 Gio disponibles avant chaque essai. `watch.py` vérifie les valeurs effectives du cgroup (24 Gio, swap nul), attend la fin de la commande au premier plan et relève le maximum RSS du processus enfant, `memory.peak` et la mémoire GPU de la carte par NVML toutes les 250 ms. Le pic VRAM est un maximum échantillonné. L'ancienne sonde `nvidia-smi` toutes les 10 s et la nouvelle sonde NVML v1 n'ont ni la même fréquence ni la même comptabilité de la mémoire réservée. Le total « planned » de la CLI est une estimation générique et ne mesure pas l'allocation réelle du KV FP8.

