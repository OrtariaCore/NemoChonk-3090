# Rapport d'optimisation — Mistral 5 Nano sur RTX 3090 (Missions 1 & 2)

- **Date** : 18 décembre 2026
- **Branche / worktree** : `jarvis/m5-mtp` (`/home/leandro/src/wt/ds4-mtp`), HEAD final : `921bae1`
- **Modèle** : `/home/leandro/models/nemochonk-ds4/nano-q8d-q3k-imx.gguf` (45,68 Gio, dense Q8_0 + MoE Q3_K, rien sous 3 bits)
- **Matériel** : AMD Ryzen 9 5900X (12 cœurs), 39 Gio RAM (plafond strict `MemoryMax=24G`, `MemorySwapMax=0`), NVIDIA RTX 3090 24 Gio (`sm_86`, PCIe Gen4 x16 24,5 Go/s, **1 seul copy engine**)
- **Contraintes respectées** : `DS4_CUDA_NO_Q8_F16_CACHE=1`, `gpu_lock.sh gpu`, cgroup 24 Gio sans swap (0 OOM sur tous les runs court/8K/15K/32K), `stash@{0}` (shadow RAM) non réappliqué, bit-identité stricte `d0 == d2` vérifiée, accord top-1 teacher-forced **99,22 %** (≥ 99 %).

---

## 1. Synthèse des performances (Avant → Après)

| Métrique (n=256, temp=0, `MemoryMax=24G`) | Début Mission 1 (`s0`) | Fin Mission 1 (`49392a4`) | **Final Mission 2 (`921bae1`)** | Gain total (M1→M2) | Gain Mission 2 |
|---|---:|---:|---:|---:|---:|
| **Génération court (`P_CODE`, d0)** | 69,13 t/s | 92,73 t/s | **94,46 t/s** | +36,6 % | +1,9 % |
| **Génération court (`P_CODE`, MTP d2)** | 83,68 t/s | 116,17 t/s | **126,04 t/s** *(pic 131,25)* | **+50,6 %** | +8,5 % |
| **Génération 8K (`q8k.txt`, 7516 tok, d0)** | 61,58 t/s *(n=64)* | 83,46 t/s | **94,40 t/s** | **+53,3 %** | +13,1 % |
| **Génération 8K (`q8k.txt`, 7516 tok, MTP d2)** | — | 87,16 t/s | **113,65 t/s** *(114,62 avec v96k)* | **+84,6 %** vs d0 | **+30,4 % (+31,5 %)** |
| **Génération 15K code (`qcode.txt`, 15376 tok, d2)** | — | — | **101,44 t/s** *(vague 3)* | — | — |
| **Génération 32K (`q32k.txt`, 30320 tok, MTP d2)** | 59,68 t/s *(d0, n=64)* | 79,02 t/s | **101,86 t/s** *(v128k+a1200)* | **+70,7 %** | **+28,9 %** |
| **Prefill 8K (`q8k.txt`, 7516 tok)** | 531,4 t/s | 1 102,9 – 1 229,5 t/s | **2 019,2 – 2 333,5 t/s** *(serveur 2 232,6)* | **×3,8 – ×4,4** | **+64 % – +90 %** |
| **Prefill 32K (`q32k.txt`, 30320 tok)** | 529,5 t/s | 1 317,4 t/s | **2 257,8 – 2 376,6 t/s** *(serveur 2 602,9)* | **×4,3 – ×4,9** | **+71 % – +98 %** |
| **Swaps RAM→VRAM pendant 8K / 32K (d2)** | 23 295 / 78 208 | 20 614 / 64 081 | **3 112 / 3 845** *(2 965 / 3 281 sans adapt)* | **−87 % / −95 %** | **−85 % / −94 %** |
| **RSS pic max sous 24G (court / 8K / 32K)** | 21,26 / 19,95 / 20,47 Gio | 21,13 / 21,65 / 22,14 Gio | **21,12 / 21,62 / 22,17 Gio** | **0 OOM** | **0 OOM** |

---

## 2. Diagnostic des causes de chute à 8K/32K (Mission 2)

Le profilage Nsight Systems (`nsys_m2b_8k.sqlite`, `nsys_m2w2b_8k.sqlite`) et l'analyse des compteurs MTP/cache ont identifié quatre goulots exacts :
1. **Attention décodage MQA scalaire + indexeur DSA non partagé** : `attn_dec3` consommait **276,7 µs/couche** (`2,21 ms/cycle`) et `dsa_scores` relisait les clés FP8 `T=3` fois (`+0,4 ms/cycle`), pénalisant directement le décodage dès 8K.
2. **Cache KV/DSA MTP non rempli pendant le prefill** : la couche MTP démarrait à `mtp_pos=0` sans aucun contexte prompt, faisant chuter l'acceptation `d1` de **67,8 % (court)** à **46,7 % (8K)** et **45,5 % (32K)**. De plus, `DS4_M5_MTP_DRAFT_VOCAB=65536` rejetait 7,0 % (8K) à 10,2 % (32K) des tokens français.
3. **Éviction massive de la hotlist VRAM par le prefill + saturation du copy engine PCIe** : la RTX 3090 n'a qu'**un seul copy engine** (0,8 ms de recouvrement sur 700 ms). L'ancien prefill déclenchait **20 614 swaps** à 8K (`2 945 ms` de D2H) et **64 081** à 32K, évictant la hotlist VRAM et les 192 experts MTP pré-chargés.
4. **Décalage domaine hotlist ↔ document** : `hotlist.txt` (code/anglais) ne couvrait pas les experts français spécifiques de `q8k.txt`/`q32k.txt`, laissant `verify` à `15,53 ms` en décodage malgré un prefill sans éviction.

---

## 3. Tableau complet des leviers (Mission 1 + Mission 2)

| Phase / Commit | Levier implémenté | Court d0 / d2 | 8K d2 (gen) | 32K d2 (gen) | Prefill 8K / 32K | RSS max | Statut |
|---|---|---:|---:|---:|---:|---:|---|
| **M1 Base (`s0`)** | Point de départ (`RAM_TIER=1`, `SEG_GRAPH=1`, `hotlist.txt`) | 69,1 / 83,7 t/s | 61,6 *(d0)* | 59,7 *(d0)* | 531 / 529 t/s | 21,26 Gio | Base |
| **M1 `f4c8301`** | Prefill MoE `ncols_max`/`mmq_x`, GDP scan registres, conv1d parallèle | 71,7 / 90,0 *(d1)* | 62,6 *(d0)* | 61,8 *(d0)* | 845 / 772 t/s | 21,19 Gio | Gardé |
| **M1 `07ded56`** | Kernel MQA prefill Ampere FP16 Tensor Core (KV partagé), `mmq_x=32`, chunk prefill | — | 60,6 *(d0)* | 55,3 *(d0)* | 1 234 / 1 252 t/s | 20,45 Gio | Gardé |
| **M1 `1892daf`** | Pipeline async Shortcut MoE + suivi RAW PCIe | 73,5 / 92,6 *(d1)* | 63,0 *(d0)* | 57,1 *(d0)* | 1 227 / 1 273 t/s | 21,19 Gio | Gardé |
| **M1 `8df81ab`** | Q3_K MoE UP half-warp (`sqrelu` fusionné) + DOWN 1-warp avec dédup `umap` + réutilisation `Q8_1` | 86,5 / 99,9 *(d1)* | — | — | — | 21,20 Gio | Gardé |
| **M1 `dd65af6`** | `token_embd` en RAM (+330 slots VRAM), scratch H2D-only décodage, tête draft MTP 64K | 87,3 / 103,3 *(d1)* | 72,4 t/s | 70,7 *(d0)* | 1 212 / 1 234 t/s | 21,65 Gio | Gardé |
| **M1 `05b4002`** | Matvec dense Q8_0 1-warp (réutilisation poids), matvec routeur F32, promotion hit-2 | 86,0 / 112,6 t/s | — | — | — | 21,15 Gio | Gardé |
| **M1 `49392a4`** | Multi-proj Q8_0 fusionné, chargements Q8_0 alignés, conv1d QKV fusionné, pré-seed 192 experts MTP | 92,7 / 116,2 t/s | 87,2 t/s | 79,0 t/s | 1 230 / 1 317 t/s | 22,14 Gio | Base M2 |
| **M1 `stash@{0}`** | *Shadow RAM clean-eviction* | 117,3 t/s | 76,6 t/s | **OOM (rc=137)** | 1 072 t/s | **23,16+ OOM** | **Écarté** |
| **M2 Vague 1 (`684aab5`)** | Prefill KV/DSA MTP batché (`rmsnorm_cat`), **Attention MQA décodage Split-K TC** (277→13,9 µs, **×20**), DSA multi-token `TT=1..4`, radix 3-pass top-k, suppression `R_in` (-50 Mo) | **95,3 / 131,3 t/s** | **110,55 t/s** *(d0: 93,2)* | **98,00 t/s** | 1 218 / 1 317 t/s | 22,15 Gio | **Gardé** |
| **M2 Vague 2+3 (`8a4299d`)** | **Prefill streaming H2D-only 4 banques (96 slots, 0 D2H, 0 éviction hotlist)**, maps MoE précalculées CPU + MMQ 1-bloc déterministe (`use_stream_k=false`) + 4 buckets de comptes (`d0==d2` 100 % bit-identique), `gdp_scan_warp_kernel` (`T>8`), skip sanitize Q8_0, aliasing VRAM (-300 Mio → `T=2048` à 7000 slots), staging embedding pinned 1× + réplication GPU | 95,5 / 126,5 t/s | 108,10 t/s *(15K: 101,4)* | 95,87 t/s | **2 170 / 2 347 t/s** *(pic 2 334 / 2 377)* | 22,16 Gio | **Gardé** |
| **M2 Exp. écartées** | *D2H différé décodage* (`+0,45 ms/cyc` sur T=3, passé opt-in `DS4_M5_DEFER_D2H=1`) ; *`MTP_PIN=1`* (`-0,38 ms` draft annulé par `-320` slots tronc `+0,39 ms` verify, opt-in) ; *`PROMOTE_HITS=4..255`* (dégrade de 108→80 t/s par misses domaine) ; *`--mtp-draft 3`* (96,3 t/s, coût verify T=4 > gain `tok/cyc`) | — | — | — | — | — | Opt-in / écarté |
| **M2 Vague 4 (`921bae1`)** | **Routeur 1-warp registres `moe_router_warp512_kernel`** (0 barrière, bit-identique) + **adaptation globale top-K en fin de prefill** (`m5_ssd_adapt_prefill_hotlist`, `DS4_M5_ADAPT_TOTAL=768/1200`, préserve tête hotlist & MTP) + tuning `DS4_M5_MTP_DRAFT_VOCAB=98304/131072` | **94,5 / 126,0 t/s** | **113,65 t/s** *(a768 déf.)* / **114,62 t/s** *(a1200+v96k)* | **101,86 t/s** *(a1200+v128k)* | **2 019 / 2 258 t/s** *(srv 2 233 / 2 603)* | **22,17 Gio** | **Final** |

---

## 4. Validation qualité & bit-identité

### 4.1 Bit-identité stricte MTP (`d0 == d2`, même binaire `921bae1`)
- **Court (`P_CODE`, 256 tok)** : `m2w4-base` vs `m2w4-d2` → **`text=IDENT ids=IDENT (1212/1212 octets)`**.
- **8K (`q8k.txt`, 7516 tok, 256 tok)** : `m2w4c-8k-d0` vs `m2w4c-8k-d2-a768` → **`text=IDENT ids=IDENT (1167/1167 octets)`**, mot-clé `ORNITHORYNQUE-4729` retrouvé (`pw=1`) sur 8K, 15K et 32K.

### 4.2 Accord top-1 teacher-forced vs référence `49392a4` (`m2_qual.sh`)
Référence exécutée avec tous les nouveaux chemins désactivés (`DS4_M5_NO_ATTN_DEC_TC=1 DS4_M5_NO_GDP_WARP=1 DS4_M5_NO_STREAM_PREFILL=1 DS4_M5_NO_MTP_PREFILL_KV=1 DS4_M5_NO_ROUTER_WARP=1 DS4_M5_ADAPT_TOTAL=0`) vs candidat final `921bae1` (`DS4_M5_PREFILL_CHUNK=2048`), 128 positions forcées par prompt (**512 positions au total**) :

| Prompt | Positions | Accord top-1 | KLD moyen |
|---|---:|---:|---:|
| `P_FR` (français) | 128 | 98,44 % | 0,001864 |
| `P_CODE` (code) | 128 | **100,00 %** | 0,001800 |
| `P_REASON` (raisonnement) | 128 | 98,44 % | 0,001178 |
| `q8k.txt` (contexte 8K, 7516 tok) | 128 | **100,00 %** | 0,003713 |
| **Total global** | **512** | **99,22 %** *(seuil ≥ 99 % OK)* | **0,002139** |

---

## 5. Validation bout-en-bout `ds4-server` unifié (`m2_srv.sh`)

Serveur unifié `-c 36864 --ssd-streaming-cache-experts 6800 --mtp --mtp-draft 2`, `DS4_M5_PREFILL_CHUNK=2048`, `DS4_M5_ADAPT_TOTAL=1200`, `DS4_M5_MTP_DRAFT_VOCAB=98304`, sous `MemoryMax=24G` :

| Requête séquentielle | Prompt / Gen | Prefill | Génération (avg 256 tok / pic steady) | Mot-clé | Remarque |
|---|---:|---:|---:|:---:|---|
| `code1` (court) | 28 / 256 | — | **118,84 t/s** *(pic 141,70)* | — | Cache chaud |
| `code2` (post-flush) | 28 / 256 | — | **114,84 t/s** *(pic 125,79)* | — | Après purge préfixe |
| `p8k` (`q8k.txt`) | 7 509 / 256 | **2 232,64 t/s** *(3,36 s)* | **104,75 t/s** *(steady 115–130 t/s)* | **Oui** | Wall total 5,81 s |
| `p32k` (`q32k.txt`) | 30 313 / 256 | **2 602,90 t/s** *(11,65 s)* | **95,32 t/s** *(steady 96–107 t/s)* | **Oui** | Wall total 14,33 s |
| `code_after32k` (court post-32K) | 28 / 256 | — | **119,58 t/s** *(1er chunk 148,15)* | — | **Hotlist 100 % préservée !** |

- **Bilan ressource serveur unifié** : RSS pic **`22,16 GiB`** (< 24G), VRAM pic **`23 620 MiB`**, **`illegal = 0`**, lecture disque en régime établi **`2,7 Mo`** (0 lecture d'expert sur NVMe).

---

## 6. Commande `ds4-server` finale recommandée

### Profil unifié jusqu'à 36K de contexte (recommandé en production)
```bash
LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
DS4_CUDA_NO_Q8_F16_CACHE=1 \
DS4_CUDA_END_STREAM_SYNC=1 \
DS4_M5_RAM_TIER=1 \
DS4_M5_HOTLIST=/home/leandro/models/nemochonk-ds4/work/perf/hotlist.txt \
DS4_M5_SEG_GRAPH=1 \
DS4_M5_PREFILL_CHUNK=2048 \
DS4_M5_ADAPT_TOTAL=1200 \
DS4_M5_MTP_DRAFT_VOCAB=98304 \
systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  /home/leandro/src/wt/ds4-mtp/ds4-server \
    --cuda \
    -m /home/leandro/models/nemochonk-ds4/nano-q8d-q3k-imx.gguf \
    -c 36864 \
    --ssd-streaming --ssd-streaming-cache-experts 6800 \
    --mtp --mtp-draft 2 \
    --host 127.0.0.1 --port 8080
```
*(Variante max débit 8K/16K : utiliser `-c 16384 --ssd-streaming-cache-experts 7000` pour atteindre **114,6 t/s** soutenus à 8K et **2 012–2 233 t/s** en prefill ; pour du 32K très majoritairement français, `DS4_M5_MTP_DRAFT_VOCAB=131072` pousse la génération 32K à **101,9 t/s**.)*
