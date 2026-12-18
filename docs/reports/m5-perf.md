# Mistral 5 Nano sur RTX 3090 : rapport de performance ds4

- Date : 18/12/2026, nuit, ~00:45 → 06:30.
- Branche : `jarvis/m5-perf`, dépôt `/home/leandro/src/ds4-m5`, commits locaux, pas de push.
- Modèle : variante D, `nano-q4d-q3k.gguf` (rien sous 3 bits, aucun requantage).
- Matériel :
  - 1× RTX 3090 24 Go, 40 Go de RAM, swap 4 Go ;
  - ~24.4 Gio disponibles quand qwen4 est arrêté.

## 0. Résultat

**Génération : 16 → 63–64 tok/s (×3.9)**, conditions du brief : prompt de code, ctx 8192, temp 0, à chaud.

- Les sorties sont **bit-identiques** à la référence (top-1 100 %, KLD 0) : l'objectif de 50 tok/s est atteint **sans aucune perte de qualité**.
- **Avec un vrai prompt rempli de 8K** (Promessi Sposi + fait au début) : **52–57 tok/s**, prefill **540–565 tok/s**, fait retrouvé.
- **À 64K rempli** : ~50 tok/s (49–51), prefill **505 tok/s**, fait retrouvé.
- **MTP en option** (`--mtp`) : **85–89 tok/s**, mais 98.2 % top-1 (quasi-égalités), donc sous le seuil de 99 % et pas activé par défaut.
- **Zéro lecture disque en régime établi** : les 14 848 experts sont tous résidents (7800 en VRAM, 7048 en RAM épinglée), disjoints.
- **256K ne tient pas proprement** : il manque ~1.5–2 Gio de RAM avec KV FP16, ~4.5 Gio avec KV FP32, et le prefill à 256K tombe à ~273 tok/s (§5).

## 1. Génération, levier par levier

Prompt de code court (36 tokens), 256 tokens générés, ctx 8192, temp 0, 1 chauffe + 2 runs.

- « tok/s » est le chiffre de ds4, qui inclut le premier token.
- « ms/token » vient du profil interne `DS4_M5_PROFILE=1`, décodage seul.

| # | Configuration (cumulative) | tok/s chauffe / r1 / r2 | ms/token | Facteur | Qualité vs réf. |
|---|---|---|---|---|---|
| 0 | Base : `--ssd-streaming`, 7800 experts en cache VRAM, le reste lu sur NVMe (~24 Go lus par run) | 16.17 / 16.02 / 15.87 | ~62 | ×1 | réf. |
| 1 | **Tier RAM épinglée disjoint** (`DS4_M5_RAM_TIER=1`) : 0 lecture disque | 52.45 / 43.17 / 41.07 | ~24 | ×2.6 | 100 % (identique) |
| 2 | + attention MQA rapide bit-exacte, scores DSA tuilés, top-k DSA déterministe | 38.8–43.0 | 23.2 | ×2.6 | sorties identiques |
| 3 | + **graphes CUDA par segment** entre les syncs MoE (`DS4_M5_SEG_GRAPH=1`) | 60.63 / 62.95 / 62.45 | 16.0 | ×3.9 | **100 %, KLD 0.0000** |
| 4 | + **attention décodage scindée** (max préfixe exact + accumulation par tranches de dimensions) : **config finale** | **63.09 / 63.32 / 64.09** | **15.8** | **×4.0** | **sorties identiques** |
| 5 | + MTP (`--mtp`), vérification T=2 aussi en graphes | 82.7–88.9 (final : 84.8) | 17.5 par cycle | ×5.3 | **98.2 %** → option seulement |
| — | MMVQ Q4_K dense (`DS4_Q4K_DENSE_VEC=1`), essayé à l'étape 1 | 60.34 / 60.41 / 59.81 | — | — | 96.3 % → refusé |

- **Via `ds4-server`** (commande §9, 3 requêtes de 256 tokens) : **63.2 tok/s en décodage** avec le binaire final (65.6 avec le binaire de 05:09), 4.2 s par requête de bout en bout.
- **Le levier 4 sert le contexte long :** sur le prompt court, l'attention ne voit que quelques dizaines de clés. À contexte rempli, il fait passer le décodage à 4K de **23.0 → 18.5 ms/token**, et à 8K de **20.8 → 18.5 ms**, en moyenne sur 3 runs.

### Prefill

| Prompt | Base | Tier RAM | + grille MMQ par expert (table expert → slot) | Final |
|---|---|---|---|---|
| 4K (3903 tok) | — | 110.9 tok/s | **516 tok/s** (sortie identique) | 536 tok/s |
| 8K (7497 tok) | — | — | 540 tok/s | **539–565 tok/s** |
| 64K (61303 tok) | — | — | 503 tok/s | **504–509 tok/s** |

Avant le tier RAM, le prefill était à ~4 tok/s : chaque chunk relisait les experts sur disque.

## 2. Contexte rempli : génération + retrouvage

Prompt `speed-bench/promessi_sposi.txt` tronqué, avec « le mot de passe du coffre est ORNITHORYNQUE-4729 » tout au début, et la question à la fin. Binaire final, graphes de segments, KV FP32.

| Contexte rempli | Config | Prefill (tok/s) | Décodage ms/token → tok/s (3 runs) | Fait retrouvé |
|---|---|---|---|---|
| ~4K (3903 tok) | ctx 8192, 7750 slots | 536 | 18.5 → 54 | oui |
| ~8K (7497 tok) | ctx 12288, 7750 slots | 565 / 539 / 554 | 17.4 / 19.1 / 18.9 → **57 / 52 / 53** | oui, les 3 runs |
| ~8K | + MTP | 549 | 22.0 ms/cycle, 1.98 tok/cycle → ~90 (réponse très prévisible) | oui |
| ~64K (61303 tok) | ctx 73728, 7200 slots | 504.0 / 508.7 | 19.7 / 20.4 → **51 / 49** (2 runs ; avant le levier 4 : 20.3 / 21.6) | oui (2 runs) |
| ~64K | + MTP (binaire de 05:04) | 496 | 24.5 ms/cycle, 1.98 tok/cycle → ~81 | oui |
| ~242K (256K) | KV FP16, 6400 slots | ~273, mesuré sur 64K avec cette config | ~40 ms/token mesuré à 61K rempli (binaire antérieur) | non mesuré : >10 min (§5) |

## 3. Où passe le temps

### Par token

Profil nsys en mode `--cuda-graph-trace=node`, phase de décodage seule, binaire final, prompt de 8K rempli :

| Poste | ms/token | Commentaire |
|---|---|---|
| Matmuls denses Q4_K/Q3_K via MMQ à T=1 (`mul_mat_q` + stream-k fixup + quantize + sanitize, ~400 lancements) | **~7.8** | Le premier poste. MMVQ ferait ~2× mieux mais change l'ordre de réduction (96.3 % top-1). |
| `mul_mat_vec_q` (28/token) | 2.8 | |
| Experts routés (`mul_mat_vec_q_moe`, 56/token) | 1.07 | |
| Attention MQA, 8 couches, 2048 clés DSA | 0.89 | Avant : 3.10 ms (kernel d'origine), puis 1.73 (v2), puis 1.13 (v3). |
| Scan GDP + conv + normes + routeur + divers | ~2.5 | |
| **Total kernels GPU** | **15.3 (sous nsys)** | |
| Copies H2D des experts manquants (pinned → VRAM) | ~1.7 (estimé) | ~15 miss/token sur le prompt court, ~7 après un prompt long. 2.58 Mio par expert. |

Ce qui limite encore :

- **Le dense passe par MMQ à T=1.** C'est la moitié du temps GPU. Un kernel mat-vec qui reproduirait exactement l'ordre de réduction de MMQ/stream-k serait le prochain levier, sans perte de qualité.
- **Les 28 synchronisations hôte par token**, une par couche MoE, pour lire le routage et décider des swaps. Elles coupent le graphe en 29 segments.
- **Les miss du cache VRAM**, payés en H2D sur le chemin critique.

### Plancher et cache

- Plancher théorique : ~3 Gio de poids lus par token à 936 Go/s ≈ 3.5 ms. On est à ~4.5× ce plancher.
- **Taux de hit du cache VRAM : 95.3 %** au décodage (court) et ~99 % pendant le prefill long.
- La hotlist qui décide quels experts vont en VRAM vient de traces de routage sur des prompts **hors bench** (t2–t5).

## 4. MTP : acceptation et qualité

**Acceptation :**

- 256 tokens en 151 cycles → **~69 % d'acceptation** du token brouillon, soit 1.69 token par cycle.
- Un cycle coûte 17.5 ms avec graphes, contre 26.1 ms en eager (58.3 tok/s).
- La sortie MTP avec graphes est **identique** à la sortie MTP eager.

**Qualité, méthode :**

- On génère avec MTP sur les 4 prompts de qualité (128 tokens, ids dumpés via `DS4_GEN_IDS_FILE`).
- On rejoue ces ids en teacher-forcing sur le chemin de référence T=1 (`DS4_LOGPROBS_FORCE`).
- On compte les positions où le token MTP est le top-1 de la référence.

**Résultat :** **98.2 %** (503/512). Par prompt : 97.7 / 96.9 / 100 / 98.4 %.

- Les 9 désaccords sont tous des quasi-égalités : le token MTP est le n°2 de la référence, avec un écart de 0.01 à 0.5 nat.
- **Cause :** la vérification T=2 utilise des kernels batchés (MMQ T=2, scan GDP à 2 pas) dont l'ordre de sommation diffère du T=1. La récurrence GDP amplifie l'écart.
- **Conclusion :** option documentée (+35 %), pas activée par défaut.

## 5. Budget mémoire

### Config recommandée (ctx 8192, KV FP32)

**VRAM (24 Go) :**

| Poste | Gio |
|---|---|
| Poids denses résidents | 2.81 |
| KV FP32 (9 couches × 640 floats/token × 8192) + compressé | 0.19 |
| Tampons d'activations | 0.04 |
| Cache experts : 7800 × 2.578 Mio | 19.64 |
| **Planifié par ds4** | **22.68** |
| **Pic mesuré** (`nvidia-smi`, contexte CUDA, pool MMQ, graphes, scores DSA 128 Mio, attention 1.5 Mio) | **23.49** (24050 Mio) |

**RAM :**

| Poste | Gio |
|---|---|
| Experts froids épinglés (disjoints de la VRAM) : 7048 × 2.578 Mio | 17.74 |
| Reste du processus | ~1.0 |
| **RSS mesuré** | **18.74** |
| Disponible avant lancement (qwen4 arrêté) | ~24.4 |
| **Marge OS** | **~5.7** |

**Zéro lecture disque :**

- `vmstat bi` montre ~1.3 Go/s seulement pendant le chargement initial (~37 s : lecture du GGUF vers la VRAM et la RAM épinglée), puis ~0 pendant le prefill et la génération.
- `read_bytes` du processus, échantillonné dans `runs/*.io`, reste plat après le chargement.
- Aucun doublon page-cache n'est utilisé : les experts sont copiés une fois.

**Swap :**

- Le swap de 4 Gio est **déjà plein avant nos runs**, occupé par les autres services.
- Pendant les runs, si/so cumulés restent à quelques dizaines ou centaines de Kio, comme la mesure de base (85/155 Kio).
- Aucun swap significatif, sauf dans les essais à 256K.

### 64K (ctx 73728, KV FP32)

- VRAM : 7200 experts (18.13 Gio) + KV ~1.6 Gio ; pic 24100 Mio.
- RAM : 7648 experts épinglés (19.25 Gio), RSS 20.2 Gio. Marge OS ~4.2 Gio.

### 256K (ctx 262144) : ne tient pas proprement

**KV :** en FP32, 262144 × 22.5 Kio = **5.6 Gio** en VRAM ; en FP16 (`DS4_M5_KV_F16=1`), 2.8 Gio.

**Avec KV FP16 :**

- Il ne reste de la place que pour **6400 experts en VRAM** (16.1 Gio). À 6550, OOM dans le pool MMQ.
- Il faut donc **8448 experts en RAM épinglée** (21.3 Gio), pour un RSS mesuré de **22.0–22.1 Gio**.
- L'OS garde ~2.0 Gio, et **du swap a été mesuré** pendant ces runs : si/so cumulés de plusieurs Mio.
- **Il manque ≈ 1.5–2 Gio de RAM** pour tenir avec ≥ 2 Go libres sans swap.

**Avec KV FP32** (seul choix conforme au critère de qualité, §6) : ~1100 experts de plus en RAM (+2.8 Gio). **Il manque ≈ 4.5 Gio.**

**Prefill :**

- Avec seulement 6400 slots, l'accès cyclique couche par couche fait tourner le LRU à vide : 724 000 miss sur 64K, contre 171 000 avec 7200 slots.
- Prefill : **273 tok/s** en chunk 512, 249 tok/s en chunk 2048.
- 242 000 tokens prendraient ~15 min, plus que les 10 min par mesure. Le run 256K complet a donc été arrêté ; il tournait à 273–313 tok/s, avec du swap.
- **La génération et le retrouvage à 256K rempli n'ont pas pu être mesurés dans les règles.**
- Le point long mesuré proprement est 64K.

**Pistes :**

- clés de l'indexeur en FP16 ;
- pas de KV MTP à 256K ;
- éviction adaptée au prefill (épinglage par couche au lieu du LRU pur) ;
- ou plus de RAM.

## 6. Contrôle qualité

Méthode :

- 4 prompts (FR, code, raisonnement, FR2), ctx 4096, `--nothink`, 128 tokens ;
- la référence est la sortie du binaire non optimisé sur le même GGUF ;
- la variante est rejouée en teacher-forcing (`DS4_LOGPROBS_FORCE`) ;
- on mesure le top-1 et la KLD (top-20 + résidu).

En plus, **chaque run du binaire final est comparé octet par octet** au run de référence correspondant (`cmp`) :

- prompt court ;
- prompts 4K, 8K et 64K ;
- MTP.

Tous sont **IDENTIQUES**.

| Variante | Top-1 | KLD | Verdict |
|---|---|---|---|
| Tier RAM | 100 % | 0 | adopté |
| Attention rapide, DSA tuilé, top-k déterministe, grille MMQ par expert | sorties identiques | — | adopté |
| Graphes de segments | **100 %** (512 pos.) | **0.0000** | adopté |
| Attention décodage scindée (v3) | sorties identiques : court, 4K, 8K, 64K, MTP | — | adopté |
| MTP + graphes | 98.2 % (quasi-égalités) | — | option |
| MMVQ dense Q4_K | 96.3 % | — | refusé (opt-in `DS4_Q4K_DENSE_VEC=1`) |
| KV FP16 vs FP32, prompt long de 8K | 96.1 % (77 pos.) | 0.0042 | refusé par défaut (opt-in `DS4_M5_KV_F16=1`, requis pour 256K) |

## 7. Ce qui n'a pas gagné

- **MMVQ Q4_K dense** : +40 % de débit avant les graphes, mais 96.3 % top-1. Laissé en opt-in.
- **`DS4_CUDA_MMQ_Q81_PERSISTENT`** : aucun gain (41.2 contre 41–43 tok/s).
- **Chunk de prefill 2048 à 256K** : pire que 512 (249 contre 273 tok/s).
- **KV FP16** : n'économise que 0.07 Gio à 8K, et fait perdre 3.9 points de top-1. Utile seulement pour 256K.
- **Graphe CUDA complet du token** (chemin `try_decode_graph` existant) : incompatible avec le tier RAM, car le routage est lu par l'hôte à chaque couche MoE. D'où les graphes par segment.
- **Hypothèse « le LRU est pollué après un long prefill »** : fausse. Après 8K, il y a moins de miss par token (~7 contre 15). Le surcoût du contexte long venait de l'attention (3.1 ms/token), corrigé au levier 4.
- **Attention scindée v1** : facteurs lus en mémoire globale dans la boucle séquentielle. Plus lente que l'original, corrigée en v2/v3 (mémoire partagée, préchargement en registres).

## 8. Détail technique des leviers gagnants

Fichiers modifiés : `ds4.c`, `ds4_cli.c`, `ds4_mistral5_cuda.cuh`, `cuda/mmq/*`.

| Levier | Commit | Effet |
|---|---|---|
| Tier RAM disjoint | 89ee0d6 | slots VRAM en LRU + RAM épinglée, swaps asynchrones, chargement trié par hotlist |
| MMVQ opt-in, profil temps | 190e39f | — |
| Attention rapide bit-exacte, DSA tuilé, top-k déterministe, grille MMQ par expert pour le prefill, KV FP16 opt-in | e832ad3 | prefill 115 → 516 tok/s |
| Graphes CUDA par segment (29 segments/token, syncs routeur et swaps sur l'hôte entre segments) | 8ea754d | 43 → 62 tok/s |
| DSA tuilé 8 tokens pour le prefill, sous-chunks DSA (le chunk de prefill n'est plus limité par le contexte), top-k 1024 threads | 27be46f | — |
| Graphes de segments pour la vérification MTP T=2 | 8b926df | MTP 58 → 89 tok/s |
| Attention décodage scindée | 39bcc17 + commit final | 3.1 → 0.89 ms/token à 8K, bit-identique |

Détail de l'attention scindée :

- Le max courant de l'online-softmax ne dépend que des scores. C'est donc un **max préfixe exact** : fmaxf est exact et associatif.
- Les facteurs `expf(m_prev − m_new)` et `expf(s − m_new)` sont calculés en parallèle avec exactement les mêmes opérandes.
- Il ne reste séquentiel que `acc = acc·e_old + e_new·v`, réparti sur 8 tranches de 32 dimensions par tête, avec V préchargé 32 clés à l'avance.

## 9. Commande `ds4-server` recommandée

**Qualité inchangée, ~63–65 tok/s, ctx 8192 :**

```sh
cd /home/leandro/src/ds4-m5
DS4_M5_RAM_TIER=1 \
DS4_M5_HOTLIST=/home/leandro/models/nemochonk-ds4/work/perf/hotlist.txt \
DS4_CUDA_END_STREAM_SYNC=1 \
DS4_M5_SEG_GRAPH=1 \
./ds4-server --cuda -m /home/leandro/models/nemochonk-ds4/nano-q4d-q3k.gguf -c 8192 \
  --ssd-streaming --ssd-streaming-cache-experts 7800 --host 127.0.0.1 --port 8080
```

Vérifiée à 05:09 (65.6 tok/s) et à 06:01 avec le binaire final (63.2 tok/s en décodage sur `/v1/chat/completions`, prête en ~40–50 s).

Variantes :

- **+35 % de débit, top-1 98.2 % :** ajouter `--mtp`.
- **Contexte 64K :** `-c 73728 --ssd-streaming-cache-experts 7200`.
- **Contexte 128K–256K, hors budget propre (§5) :** `DS4_M5_KV_F16=1`, avec `--ssd-streaming-cache-experts 6400` à 256K.
- Garder ≥ 0.5 Gio de VRAM libre : une capture de graphe qui tombe en OOM fait échouer le token.
- Démarrage : ~40 s pour charger 37 Gio d'experts. Ensuite, aucune lecture disque.

Variables utiles :

- `DS4_M5_ATTN_DEC_OLD=1` ou `DS4_M5_ATTN_DEC_V2=1` : anciennes attentions ;
- `DS4_M5_NO_XMAP=1` : ancien prefill MoE ;
- `DS4_M5_PROFILE=1` : profil interne ;
- `DS4_GEN_IDS_FILE` : dump des ids générés.

## 10. Reproduire

Scripts dans `/home/leandro/models/nemochonk-ds4/work/perf/` :

- `bench2.sh` : débit, VRAM, RSS, vmstat, `/proc/pid/io` ;
- `qual.sh` et `kld.py` : qualité ;
- `qual_mtp.sh` : qualité MTP ;
- `qual_long.sh` : prompt long ;
- sessions GPU `s*.sh` via `../gpu_session.sh` (arrête qwen4 et le redémarre par trap, même en échec). Série finale : `s29.sh`.

Résultats bruts dans `summary.txt` et `runs/`.
