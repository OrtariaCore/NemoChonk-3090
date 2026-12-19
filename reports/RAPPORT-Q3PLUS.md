# Rapport — Mistral 5 Nano : arrondi optimisé des experts Q3_K (`nano-q8d-q3k-opt.gguf`) vs référence BF16

- **Date** : 19 décembre 2026
- **Branche / worktree** : `jarvis/m5-mtp` (`<local>`)
- **Commits clés** : `684a320`, `b07669c` (correctifs relecture Astra), `80fd72d` (dump logits complets + KLD exacte FP64), `8324c05` (collecteur propre)
- **Référence** : `models/nano-ref-bf16d-mxfp4.gguf` (denses BF16 + experts MXFP4 natifs)

---

## 1. Livrable & vérification de format

| Propriété | `nano-q8d-q3k-imx.gguf` (D8-imx actuel) | `nano-q8d-q3k-opt.gguf` (nouveau) |
|---|---|---|
| Chemin | `models/nano-q8d-q3k-imx.gguf` | `models/nano-q8d-q3k-opt.gguf` |
| Taille exacte | `45 681 399 808` octets (42,54 GiB) | `45 681 399 808` octets (42,54 GiB, **écart 0 o**) |
| Schéma GGUF | v3, 1 139 tenseurs, 41 KV (denses Q8_0, experts routés Q3_K) | **100 % identique** (noms, formes, qtypes et offsets bit-à-bit) |
| Changement runtime `ds4` | — | Aucun (format binaire `block_q3_K` strictement identique) |
| SHA-256 | `b3019558d4902a0e57ede416a0f705b4555b76fc728b69d957b19f7efbf75db3` | `a19333278ed950b67f8023e82dcc0b0396c4d48ac82307c96f18dafe1f16df88` |

---

## 2. Résolution complète de la relecture indépendante (`ASTRA_REVIEW_1.md`)

Tous les points de la relecture Astra ont été corrigés et vérifiés **avant** le sweep et la conversion complète :

1. **BLOQUANT 1 (course CUDA dans la CD — `m5_q3k_gptq.cu`)** : toutes les barrières de fin d'itération (`__syncthreads()`) dans `k_q3k_full_hessian_cd` sont désormais inconditionnelles ; le test de parité exact a également révélé et corrigé un rechargement périmé de `hdr[b]` lors du polish de super-échelle (corrigé par diffusion explicite via `__shared__ float sh_d_new`). Validé par parité CPU/GPU **`0.000e+00`** et **déterminisme binaire exact sur 2 runs** (`mode=1` et `mode=2`).
2. **BLOQUANT 2 (saut d'un prompt sur deux — `ds4.c` & `build_m5_actcollect.sh`)** : `imatrix_trim_block` retourne désormais la position et l'octet réellement écrasés par `\0` pour les restaurer exactement avant l'itération suivante. Vérifié par smoke-test 6/6 prompts (`prompts=6`, `expected_prompts=6`, `stopped_early=0`), puis **recollecte complète** à 350 000 tokens (923 prompts contigus, 99,83 % des experts couverts).
3. **IMPORTANT 3 (zéro fuite — `m5_build_calib.py`)** : imposition stricte des 32 prompts d'évaluation + 26 tâches (échec bruyant si absents), filtrage Unicode NFKC par 6-grammes de mots et fenêtres de caractères incluant CJK (`ml4` chinois, `ml5` japonais), puis **audit indépendant** sur le fichier écrit : `32 prompts + 26 tâches (full=58, slices64=2641, nonlatin8=34, leaks=0)`.
4. **IMPORTANT 4 (vrai test de parité CPU/GPU — `m5_q3k_opt_convert.py`)** : comparaison exacte des valeurs déquantifiées CPU (`ds4q_dequantize_q3_k_row`) contre `d_Q_up` (4 096×768) et `d_Q_dn` (768×4 096) sur 2 couches × 2 experts × 2 modes (`mode=1` et `mode=2`) + déterminisme binaire 2 runs : **`max_abs_diff UP=0.000e+00, DOWN=0.000e+00`**.
5. **IMPORTANT 5 (contrôle strict de calibration — `validate_acts_dir`)** : vérification obligatoire des 28 couches/slots, dimensions `(512, 768, k=10)`, tailles exactes des 28 fichiers binaires, `stopped_early=0`, `tokens >= 350000`, et couverture `.counts >= 99 %` (échec bruyant sinon).
6. **IMPORTANT 6 & 7 (protocole ≤ 8K & analyse stricte)** : exclusion explicite de `long3` (8 722 tok > 8 192), comparaison uniforme sur les **31 prompts ≤ 8K** (4 960 positions), renommage « KLD approx. top-20 », arrêt immédiat au moindre fichier manquant, longueur divergente ou token forcé inattendu (y compris dans `ds4_cli.c` si le fichier `DS4_LOGPROBS_FORCE` est introuvable/vide).
7. **MINEURS 8–10 (`quants.c` & `m5_q3k_gptq.cu`)** : `pthread_once` + propagation d'erreurs threads/malloc dans `quants.c`, tampon dédié `d_W_dn_adj` sans aliasing pour GPTAQ, contrôles `isfinite()` explicites et clamp avant arrondi entier.

---

## 3. Méthode d'arrondi Q3_K & sweep held-out

### Collecte propre d'activations réelles
- Dataset `work/q3plus/m5_calib_350k.txt` : 1 298 prompts diversifiés (agent, code, source, langues FR/EN/DE/ES/CJK, raisonnement think/nothink, maths, contexte long), **0 fuite** vérifiée.
- Collecte via `ds4-actcollect` (`nano-q8d-q3k-imx.gguf`, `ctx=8192`) : **350 000 tokens** sur 923 prompts en 394,4 s (887,5 tok/s), `stopped_early=0`, couverture **14 312 / 14 336 experts (99,83 %)**, `>=8` : 99,67 %, `>=32` : 99,33 %, `>=128` : 98,16 %.

### Algorithme de quantification (`gguf-tools/m5_q3k_gptq.cu`)
Pour chaque expert routé `e ∈ [0..511]` des 28 couches MoE (14 336 experts, 28 672 matrices) :
1. **UP (`4096 × 768`)** : Hessienne complète $H_{\text{up}} = \frac{1}{N} X_{\text{lat}}^T W_{\text{route}}^2 X_{\text{lat}}$ (768×768) avec shrinkage hors-diagonale `shrink_up=0.10` et amortissement `damp_up=0.01`, inversion Cholesky exacte FP32 $U = \text{chol}(H^{-1})^T$, GPTQ par super-blocs de 256 colonnes avec poids de Schur $1/U_{ii}^2$ et ré-optimisation dynamique des sous-échelles Q3_K 6 bits, suivi de **2 passes de descente par coordonnées (CD) exacte sous Hessienne complète**.
2. **DOWN (`768 × 4096`)** : Hessienne complète $H_{\text{dn}} = \frac{1}{N} H_q^T H_q$ (4096×4096) calculée sur les activations post-$\text{ReLU}^2$ quantifiées (`qup_hdn=1`), avec `shrink_dn=0.50` et `damp_dn=0.01`.
3. **GPTAQ (`alpha=0.65`, experts avec $N \ge 2048$)** : compensation asymétrique dans DOWN de l'erreur introduite par UP : $W_{\text{dn}}^{\star} = W_{\text{dn}} + \alpha \, W_{\text{dn}} (C_{\text{cross}}/N) H_{\text{dn}}^{-1}$ où $C_{\text{cross}} = (H_{\text{fp}} - H_q)^T H_q$, puis GPTQ + 2 passes CD exacte.
4. **Experts MTP & repli rare (`< 8` tokens)** : recherche jointe optimale des échelles Q3_K sur GPU (`mode=0` uniforme).

### Sweep de validation held-out (split 80/20 non vu, 3 couches × 24 experts = 72 experts)

| Configuration | `UP_relMSE` | `DN_relMSE` | `E2E_relMSE` (held-out) | Temps conv. 14 336 exp. |
|---|---:|---:|---:|---:|
| `diag_opt_unw_up` (opt-échelles seul, sans GPTQ) | 0,085671 | 0,004662 | 0,061221 | ~5 min |
| `diag_opt_w_up` (opt-échelles + poids routeur) | 0,084298 | 0,004662 | 0,059701 | 9,9 min (réel) |
| `gptq_d01_sh025` (GPTQ + Schur + dyn subscale) | 0,007022 | 0,001748 | 0,006105 | ~39 min |
| `gptq_cd2_nop` (+ CD exacte 2 passes, `pol=0`) | 0,006679 | 0,001637 | 0,005758 | ~49 min |
| `gptq_cd2_nop_sh010` (`sh_up=0.10`, `pol=0`) | 0,006524 | 0,001636 | 0,005658 | ~49 min |
| `gptq_cd2_pol` (+ polish échelles sous H) | 0,006496 | 0,001615 | 0,005612 | ~82 min |
| `gptq_cd2_nop_a050` (+ GPTAQ `alpha=0.50`, `pol=0`) | 0,006679 | 0,002200 | 0,004656 | ~52 min |
| **`gptq_cd2_nop_a065_sh50` (`alpha=0.65`, `sh_dn=0.50`)** | **0,006679** | **0,002569** | **0,004506** | **56,8 min (réel)** |
| `gptq_cd2_pol_a065` (idem + `pol=1`) | 0,006496 | 0,002545 | 0,004503 | ~86 min |

Le gain massif vient de la **pleine Hessienne GPTQ sur le latent UP (768)** (réduction d'un facteur 12–13× de l'erreur UP corrélée) combinée à GPTQ+CD2 sur DOWN et à la compensation asymétrique UP→DOWN (GPTAQ, -18 % supplémentaires sur la MSE E2E held-out). La configuration retenue pour `nano-q8d-q3k-opt.gguf` combine `sh_up=0.10`, `sh_dn=0.50`, `cd=2`, `pol=0`, `gptaq=0.65` (conversion complète en **3 408 s = 56,8 min**, RAM ≤ 14 Go).

---

## 4. Protocole KLD exacte (métrique principale)

- **Dump opt-in** (`DS4_DUMP_LOGITS_DIR`, aucune modification du comportement par défaut de `ds4`) : format binaire `DS4L` v1 stockant à chaque position les **262 144 logits** en FP16 décalés par `max_logit` (`logit[i] - max_logit`). Validation autonome FP32 vs FP16 décalé sur `fr1` (16 positions) : erreur KLD moyenne **`1,46 × 10^-8`**, max **`6,37 × 10^-8`**, top-1 16/16, top-5 16/16.
- **Calculateur autonome FP64** (`gguf-tools/m5_exact_kld.c` + `m5_exact_kld.py`, compilé `-fno-fast-math`) : calcule $\text{KL}(P_{\text{BF16}} \parallel Q_{\text{cand}})$ exact sur les 262 144 tokens en double précision IEEE-754, avec vérification stricte de chaque fichier, nombre de pas, finitude et identifiant de token forcé.
- **Corpus** : **31 prompts ≤ 8K tokens** (`4 960` positions en teacher-forcing × 160 tokens ; `long3` = 8 722 tokens exclu). La référence BF16 relancée en mode logits complets (21 min, 2,5 Go dans `work/q3plus/logits/bf16/`) est **31/31 bit-identique** à la référence historique.

---

## 5. Résultats qualité vs BF16+MXFP4 (31 prompts ≤ 8K, 4 960 positions, V = 262 144)

### Table principale — KLD exacte FP64 (et KLD approx. top-20 en colonne secondaire)

| Modèle | KLD exacte **moy.** | KLD exacte **méd.** | KLD exacte **p90** | KLD exacte **p99** | KLD exacte **max** | Top-1 | Top-1 ∈ Top-5 | Overlap Top-5 | Same Top-5 set | *KLD approx. top-20* (moy. / p99) | Parité gloutonne (préfixe / moy. 1re diff.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D8-imx actuel** (`nano-q8d-q3k-imx.gguf`) | 0,05101 | 0,00424 | 0,14111 | 0,58495 | 4,01299 | 92,78 % | 99,86 % | 87,81 % | 48,33 % | *0,04879 / 0,57038* | 18,81 % (30,1 tok, méd. 24) |
| Opt-échelles seul (`diagopt`, `mode=0`) | 0,05442 | 0,00419 | 0,15367 | 0,59754 | 8,47731 | 92,34 % | 99,82 % | 87,35 % | 47,44 % | *0,05236 / 0,59070* | 18,04 % (28,9 tok, méd. 29) |
| **`nano-q8d-q3k-opt.gguf` (GPTQ+CD2+GPTAQ)** | **0,03619** | **0,00290** | **0,10291** | **0,41976** | **2,12772** | **93,95 %** | **99,86 %** | **89,51 %** | **53,95 %** | ***0,03472 / 0,40101*** | **25,85 % (41,4 tok, méd. 37)** |
| *Gain `q3k-opt` vs D8-imx* | **-29,1 %** | **-31,6 %** | **-27,1 %** | **-28,2 %** | **-47,0 %** | **+1,17 pp** | 0,00 pp | **+1,70 pp** | **+5,62 pp** | *-28,8 % / -29,7 %* | **+7,04 pp (+37,4 %)** |
| Borne haute **A** (`nano-q8d-mxfp4.gguf`, 52 Go) | 0,00239 | 0,00015 | 0,00617 | 0,03023 | 0,17690 | 98,87 % | 100,00 % | 96,77 % | 84,46 % | *0,00232 / 0,02965* | — |

> **Enseignement de l'ablation** : l'optimisation d'échelles purement diagonale (`diagopt`, sans pondération `sqrt(sigma2+x^2)` de llama.cpp) dégrade légèrement la KLD (+6,7 % vs D8-imx) car le latent 768 des experts est fortement corrélé entre canaux ; c'est la **compensation pleine Hessienne (GPTQ + CD2 + GPTAQ)** qui apporte tout le gain (**-29,1 %** de KLD exacte vs D8-imx, **-33,5 %** vs `diagopt`).

### Ventilation par catégorie (KLD exacte moyenne FP64 & Top-1 : D8-imx → `nano-q8d-q3k-opt.gguf`)

| Catégorie | Pos. | D8-imx KLD ex. | **`q3k-opt` KLD ex.** | Delta KLD | D8-imx Top-1 | **`q3k-opt` Top-1** | Delta Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fr` | 800 | 0,05512 | **0,04577** | -17,0 % | 93,12 % | **93,12 %** | +0,00 pp |
| `en` | 800 | 0,07687 | **0,05793** | -24,6 % | 89,12 % | **91,75 %** | +2,63 pp |
| `multilingual` | 800 | 0,07873 | **0,05043** | **-35,9 %** | 90,75 % | **91,38 %** | +0,63 pp |
| `code` | 960 | 0,03979 | **0,03100** | -22,1 % | 91,88 % | **93,12 %** | +1,24 pp |
| `math` | 800 | 0,02704 | **0,02013** | -25,6 % | 95,50 % | **97,00 %** | +1,50 pp |
| `extraction` | 480 | 0,02771 | **0,01293** | **-53,3 %** | 96,67 % | **96,67 %** | +0,00 pp |
| `long8k` (`long1`+`long2`) | 320 | 0,03534 | **0,01288** | **-63,6 %** | 96,25 % | **98,75 %** | +2,50 pp |

Toutes les 7 catégories s'améliorent nettement en KLD exacte (-17 % à -64 %), avec un gain spectaculaire en multilingue (-36 %), extraction (-53 %) et contexte 8K (-64 %, `max` KLD divisée par 16 : 4,013 → 0,245).

---

## 6. Contrôle vitesse & mémoire sous plafond 24 Go

Protocole : `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0`, `--ssd-streaming --ssd-streaming-cache-experts 7000`, `DS4_M5_RAM_TIER=1`, `DS4_M5_SEG_GRAPH=1`, `--mtp --mtp-draft 2`, `--temp 0 -n 256 --nothink`.

| Charge | Modèle | Contexte | Prefill (tok/s) | Génération (tok/s) | MTP tok/cycle (d1 / d2) | VRAM cache / RAM tier |
|---|---|---:|---:|---:|---:|---|
| Court (`code1`, 35 tok) | D8-imx | 4 096 | 37,6 | 123,57 | 2,257 (72,6 % / 73,2 %) | 17,62 GiB / 20,52 GiB |
| Court (`code1`, 35 tok) | **`nano-q8d-q3k-opt`** | 4 096 | 56,1 | **128,41** (+3,9 %) | **2,306** (73,9 % / 77,8 %) | 17,62 GiB / 20,52 GiB |
| 8K (`long1`, 7 516 tok) | D8-imx | 16 384 | 2 237,2 | 112,06 | 1,903 (58,2 % / 55,1 %) | 17,62 GiB / 20,52 GiB |
| 8K (`long1`, 7 516 tok) | **`nano-q8d-q3k-opt`** | 16 384 | **2 279,7** | **119,64** (+6,8 %) | **2,107** (72,7 % / 52,3 %) | 17,62 GiB / 20,52 GiB |

Empreinte VRAM et RAM strictement identiques ; le débit de génération est même légèrement supérieur (+3,9 % à +6,8 %) grâce à une meilleure acceptation MTP due à la distribution plus fidèle du modèle principal.

---

## 7. Artéfacts conservés & espace disque

- Modèle livré : `models/nano-q8d-q3k-opt.gguf` (45 681 399 808 o, `sha256: a19333278ed950b67f8023e82dcc0b0396c4d48ac82307c96f18dafe1f16df88`)
- Logits complets conservés : `models/work/q3plus/logits/` (`bf16/` 2,5 Go, `d8imx/` 2,5 Go, `q3k_gptaq/` 2,5 Go)
- Rapports détaillés & résumés JSON : `models/work/q3plus/qual/{d8imx,diagopt,q3k_gptaq,refa}/`
- Modèles originaux préservés (`nano-q8d-q3k-imx.gguf`, `nano-ref-bf16d-mxfp4.gguf`, `nano-q8d-mxfp4.gguf`, source `/srv/ia/modeles/nemochonk-src`) ; espace libre sur `/` : **206 Go** (≥ 60 Go).
