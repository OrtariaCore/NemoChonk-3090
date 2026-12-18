# Mistral 5 Nano → ds4 — partie A : conversion MXFP4 d'origine (`nano-q8d-mxfp4.gguf`)

Branche `jarvis/m5-convert` (commits `7b6a2df`, `967f9ce`), reprise sur `jarvis/m5-q3k`.
Machine : RTX 3090 24 Go (sm_86), 40 Go de RAM (~16-19 Go réellement disponibles, swap 4 Go plein),
source sur NFS (`/srv/ia`), sortie sur `/dev/sda1`.

## 1. Convertisseur patché (`gguf-tools/mistral5_convert.py` + `gguf-tools/quants.c`)

- Le checkpoint Mistral 5 stocke les experts routés en **MXFP4 natif** :
  `experts.E.wN.weight` (U8, deux nibbles E2M1 par octet, ordre OCP entrelacé)
  + `weight_scale` (E8M0, un octet pour 32 valeurs).
- Pour A, ces poids sont **recopiés sans requantification** :
  `ds4q_mxfp4_ocp_repack` (C) réordonne les nibbles OCP (v[2j]=lo, v[2j+1]=hi) vers le bloc ds4
  `block_mxfp4` de 17 octets (`e8m0`, puis 16 octets avec lo = élément j, hi = élément j+16).
  C'est une bijection : ni arrondi ni perte.
- Les autres types d'experts (Q3_K, Q4_K…) sont requantifiés à partir des valeurs MXFP4 exactes.
  Cela passe par des threads C (`ds4q_quantize_raw_mt`, `src_fmt=3`).
- L'option `--expert-down-quant` permet un type différent pour up et down (utilisé pour la variante E).
- Le flux est streamé :
  - les experts du lot suivant sont préchargés ;
  - l'écriture de la sortie est asynchrone ;
  - le cache de pages de la source et de la sortie est vidé au fil de l'eau, ce qui borne la mémoire.
- Les tenseurs denses sont en Q8_0 (option `--quant q8_0`). Les scales BF16 `*.qscale_weight` (MXFP8 optionnel) sont ignorées.

## 2. Preuve que le repack est bit-exact (mesuré)

1. `work/prove_mxfp4.py` → `work/prove-mxfp4.txt`. Le script prend 24 experts réels (up/w1 et down/w2), répartis sur 4 couches.
   - Il décode la source avec un décodeur numpy OCP **indépendant**.
   - Il compare le résultat au chemin ds4 : `ds4q_mxfp4_ocp_repack`, puis le décodage C `ds4q_dequantize_mxfp4_row` (identique à `ds4.c`), et aussi un décodeur numpy du layout ds4.
   - Il vérifie enfin que le repack inverse redonne les octets d'origine.
   - Résultat : `TOTAL 2359296 blocks, E8M0 range [63,125], ALL BIT-EXACT: True` (max|diff| = 0 partout).
2. `work/gguf_verify.py` → `work/verify-A.txt` : 28 tranches d'experts lues **dans le GGUF écrit**, y compris le bloc MTP.
   - Chacune est comparée à un repack frais de la source.
   - Résultat : `bytes-identical=True values-identical=True` pour toutes, `ALL OK: True`.

## 3. Conversion (mesuré)

| Fichier | Durée | Pic mémoire (cgroup, MemoryMax=12G) | Taille |
|---|---|---|---|
| `nano-q8d-mxfp4.gguf` | **1236 s** (20 min 36 s) | 6311 MiB (anon 3823 MiB) | 55 168 915 456 octets = **51,38 GiB** |

Composition :
- 414 tenseurs Q8_0 : 4,98 GiB ;
- 58 tenseurs d'experts MXFP4 (28 couches MoE + MTP, up et down) : 46,22 GiB ;
- 667 tenseurs F32 : 0,18 GiB.

Au total, 1139 tenseurs.

## 4. Fonctionnement (mesuré, `--temp 0 -n 64`)

Les deux prompts donnent une sortie cohérente (`work/runs/A-fr.out`, `A-code.out`).
- Prompt FR (ciel bleu) : le modèle raisonne correctement (diffusion de Rayleigh) dans son bloc `[THINK]`.
- Prompt code (moyenne d'une colonne CSV) : le plan est correct (module `csv`, gestion d'erreurs).

Remarque : Mistral 5 émet `[THINK]` même avec `--nothink`. Avec 64 tokens, on ne voit donc que le début du raisonnement. Les tâches de code ont été jouées avec `-n 1500`, et A en réussit 3 sur 3 (voir RAPPORT-Q3.md).

## 5. Bench de A (mesuré)

Commande :

```
DS4_M5_PROFILE=1 ds4 --cuda --ssd-streaming --ssd-streaming-cache-experts 5000 -c 8192 --temp 0 -n 256 -p "<prompt code CSV>"
```

- 5000 slots, soit un pool de 15,56 GiB en VRAM. C'est le maximum sans OOM : à 5200, il y a 914 replis OOM du scratch MMQ.
- 1 chauffe + 2 runs, qwen4 arrêté, aucune conversion en parallèle.

| Run | gen tok/s | prefill tok/s | hit rate | misses | io_ms | VRAM max | si/so (pages, somme) |
|---|---|---|---|---|---|---|---|
| chauffe | 6,66 | 2,88 | 87,8 % | 9960 | 47 509 | 23 492 MiB | 743 / 2511 |
| r1 | 8,58 | 3,24 | 87,8 % | 9960 | 37 576 | 23 492 MiB | 635 / 2683 |
| r2 | 10,21 | 3,48 | 87,8 % | 9960 | 32 032 | 23 492 MiB | 1515 / 2494 |
| MTP r1 (`--mtp --mtp-timing`) | 9,36 | 4,00 | 88,1 % | 11 489 | 33 528 | 23 492 MiB | 103 / 934 |
| MTP r2 | 9,30 | 3,91 | 88,1 % | 11 489 | 33 943 | 23 492 MiB | 79 / 126 |

- Acceptation MTP : 105 sur 151 cycles (69,5 %).
- RAM système pendant les runs : ~20 Go utilisés, 16,7 à 17,2 Go de cache de pages, 2 à 3,7 Go libres, swap 4 Go plein.
- Lecture disque : ~0,88 Go/s en moyenne, ~1,8 à 2 Go/s en pointe.

Analyse :
- **La vitesse est limitée par l'I/O des experts manqués.** Il y a environ 39 misses par token, à ~3,4 Mo chacun.
  - io_ms vaut environ 32 à 38 s sur un run de 39 à 45 s.
  - L'écart entre r1 et r2 vient du cache de pages qui se remplit.
- MTP n'apporte presque rien (+0 à +9 %). Chaque token proposé ajoute ses propres misses (11 489 contre 9960), et le goulot reste le disque.

Les variantes Q3_K (D, D8, E) et la comparaison de qualité sont dans `RAPPORT-Q3.md`.

Addendum (02:10, mesuré) : avec les patchs I/O de la branche `jarvis/m5-q3k`
(`DS4_M5_SSD_CHUNK_KB=256 DS4_M5_SSD_PIN=1`, désactivés par défaut), A passe à **15,42 / 17,08 tok/s**,
et **14,46 / 16,60** avec MTP. La sortie est identique et les hits/misses aussi.
