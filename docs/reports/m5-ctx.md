# Mistral 5 Nano : contexte 256K sur PC 3090 + 32 Go — KV FP8, éviction prefill

*Jarvis, 18/12/2026, 10:25 → 13:35. Branche `jarvis/m5-ctx` (depuis `jarvis/m5-mid`), commits locaux, pas de push.*

- Cible : PC RTX 3090 24 Go + 32 Go de RAM, simulé par `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0`.
- Modèle : D8 `nano-q8d-q3k.gguf` (denses Q8_0, experts Q3_K), config rapide du RAPPORT-PERF + `DS4_CUDA_NO_Q8_F16_CACHE=1`.
- **(M)** = mesuré ici ; **(R)** = repris d'un rapport précédent ; **(E)** = estimé ; **(S)** = simulé sur trace réelle.
- Scripts, logs, résultats bruts : `/home/leandro/models/nemochonk-ds4/work/ctx/` (`lib.sh`, `bench.sh`, `s1.sh`…`s5.sh`, `evsim.c`, `kld.py`, `qsum.py`, `summary.txt`, `runs/`).

## Résumé (8 lignes)

1. **256K tient** : 242 612 tokens remplis, pic cgroup de 21,0 Gio, 2,9 Gio de marge sous 24G, mot de passe retrouvé, aucune lecture d'expert sur disque. Prefill 482 tok/s (8 min 23), génération 50,6 tok/s (M).
2. **KV FP8 e4m3 + clés d'indexeur DSA FP8** : échelle FP32 par (token, tête), déquantification dans les kernels d'attention et DSA. Le cache passe de 22,5 à 5,1 Kio/token, soit 1,27 Gio à 256K au lieu de 5,6 Gio (−4,4×) ; la VRAM libérée va aux experts.
3. Qualité contre FP32 sur 4 prompts (8K, 16K roman, 15K code, 32K) : top-1 98,0 %, KLD 0,0042, mot de passe 4/4. Le FP16 donne 97,3 %, 0,0074, 3/4. Le critère « écart ≤ FP16 » est rempli, donc **FP8 par défaut** (`DS4_M5_KV=f32 DS4_M5_IDX=f32` pour le chemin exact).
4. **Éviction prefill** : score « distance cyclique jusqu'au retour de la couche + cycles manqués » au lieu du LRU. Défauts −68 à −77 % ; prefill ×1,76 à 8K, ×1,84 à 32K, ×1,47 à 64K. La sortie reste bit-identique, et le prefill reste vers 510–520 tok/s jusqu'à 128K.
5. **KV MTP** : plus alloué sans `--mtp` (0,16 Gio en FP8, 0,63 Gio en FP32 à 256K, pour rien) ; `DS4_M5_MTP_KV=1` le remet.
6. Sous 24G : 64K = 20,3 Gio / 521 tok/s / 56 tok/s ; 128K = 20,6 Gio / 510 / 56 ; 256K = 21,1 Gio / 482 / 51 (RSS / prefill / génération). Le mot de passe est retrouvé partout.
7. Commande (§6) : `ds4-server … -c 262144 --ssd-streaming-cache-experts 6350` avec la config rapide du RAPPORT-PERF et `DS4_CUDA_NO_Q8_F16_CACHE=1`. Vérifiée en serveur à 256K : 544 tok/s de prefill sur 61K, 56 tok/s de génération, mot de passe retrouvé. Utiliser 6 150 slots si l'écran est sur la 3090.
8. **Bug antérieur trouvé et corrigé** : en serveur, les graphes par segment (`DS4_M5_SEG_GRAPH=1`) rejouaient un tampon libéré (`mmq_down_scratch` réalloué par le prefill de la requête suivante), d'où un crash au 1er token décodé. Corrigé et vérifié à 256K. Autres limites : qualité FP8 mesurée sur 4 × 128 positions ; LRU non mesuré au-delà de 64K.

## 1. KV FP8 (e4m3) + clés d'indexeur DSA FP8

### Implémentation

- **Format.** Une ligne K (ou V) par token et par tête = 256 octets e4m3 + 1 échelle FP32 (amax/448), soit 260 o.
  - Le modèle est en MQA (1 tête KV × 256), donc « par tête » = « par token ».
  - Une ligne de clé d'indexeur DSA = 128 o e4m3 + 4 o d'échelle.
  - C'est l'équivalent de `fp8_kv_cache` / `fp8_indexer` de la référence Mistral.
- **Écriture.**
  - `kv_store_fp8_kernel` quantifie K et V en un seul lancement.
  - `layernorm_fp8_kernel` fusionne la LayerNorm des clés d'indexeur et la quantification.
  - L'encodeur est maison (RNE, saturation à 448), sans `cuda_fp8.h`, pour que ROCm compile toujours.
- **Lecture.** La déquantification se fait dans les kernels :
  - attention prefill (`attn_mqa_fast_kernel<uint8_t>`) ;
  - décodage v3 (`attn_dec_scores3/accum3<uint8_t>`) ;
  - scores DSA (`dsa_scores_tiled{,8}_kernel<IM>`).
- **Astuce de décodage.** L'octet e4m3 est replacé dans un motif FP16 : `((b&0x80)<<8)|((b&0x7f)<<7)` vaut v/256, et le facteur 256 est replié dans l'échelle.
  - Cela coûte 2 opérations entières, sans table.
  - Les sous-normaux restent exacts malgré `--use_fast_math`.
- **Variantes.**
  - Une variante INT8 (`DS4_M5_KV=q8`, `DS4_M5_IDX=q8`, amax/127) est disponible pour comparaison.
  - Le FP16 reste disponible (`DS4_M5_KV=f16`).
- **Chemin exact.** Avec `DS4_M5_KV=f32 DS4_M5_IDX=f32`, les chemins FP32 et FP16 restent bit-identiques à l'ancien code (échelle constante 1.0).
- **Snapshots de session.**
  - Ils dimensionnent les lignes selon le mode.
  - Le tag de payload inclut le mode, ce qui empêche de recharger un snapshot FP32 en FP8.
  - Cela corrige au passage une taille de payload fausse en FP16 qui existait déjà.

### Gain mémoire (calcul exact)

| cache | octets/token (8 couches tronc) | à 128K | à 256K |
|---|---|---|---|
| FP32 (ancien défaut) | 8 × 2 560 = 20 480 | 2,50 Gio | 5,00 Gio |
| FP16 KV + idx FP32 | 8 × 1 536 = 12 288 | 1,50 Gio | 3,00 Gio |
| **FP8 KV + idx FP8** | 8 × 652 = 5 216 | 0,64 Gio | **1,27 Gio** |
| couche MTP (seulement avec `--mtp`) | +1 couche | +0,08 / +0,31 Gio | +0,16 Gio (FP8) / +0,63 Gio (FP32) |

À 256K, le FP8 libère **3,7 Gio de VRAM** par rapport au FP32 :

- Cela fait environ 1 450 paires d'experts de plus en VRAM, donc autant de moins en RAM avec le tier RAM.
- Estimation (E) à partir de la RSS mesurée à 256K (experts en RAM × 2,578 Mio + 0,96 Gio de base) :
  - avec l'ancien code (KV FP32 + KV MTP, 5,6 Gio), environ 4 600 slots et environ 25,4 Gio de RSS : **cela ne tient pas sous 24G** ;
  - avec le meilleur réglage précédent (FP16 + MTP), environ 23,2 Gio : la marge de 0,8 Gio est inférieure aux 2 Gio demandés, et le FP16 perd le mot de passe sur un prompt.

### Qualité (M) — référence = KV FP32 + indexeur FP32

Méthode :

- La référence génère 128 tokens en glouton (`--dump-logprobs`).
- Chaque variante est rejouée en teacher forcing (`DS4_LOGPROBS_FORCE`).
- On mesure l'accord top-1 et la KLD moyenne (top-20 plus résidu).
- MdP : le mot de passe `ORNITHORYNQUE-4729`, placé au début du prompt, apparaît-il dans la suite argmax de la variante ? Il apparaît dans le texte de la référence pour les 4 prompts.

Tous les runs se font sous le plafond de 24G, avec D8.

| prompt | FP16 | **FP8 KV + idx FP8** | FP8 KV, idx FP32 | INT8 KV + idx |
|---|---|---|---|---|
| p8k, 7,5K tok | 100 % / 0,0018 / oui | 98,4 % / 0,0034 / oui | 99,2 % / 0,0031 / oui | — |
| p32k, 30K tok | 94,5 % / 0,0037 / oui | 97,7 % / 0,0045 / oui | — | — |
| roman 16K, 15,6K tok | 97,7 % / **0,0215** / **non** | 98,4 % / 0,0040 / oui | — | 97,7 % / 0,0186 / **non** |
| code 15K, 15,4K tok | 96,9 % / 0,0026 / oui | 97,7 % / 0,0050 / oui | — | 95,3 % / 0,0030 / oui |
| **moyenne 4 prompts** | **97,3 % / 0,0074 / 3/4** | **98,0 % / 0,0042 / 4/4** | | |

Chaque case donne l'accord top-1, puis la KLD, puis le MdP.

- **Le critère du brief est rempli** : en moyenne, l'écart du FP8 est ≤ celui du FP16 (meilleur top-1, KLD plus faible, 4/4 mots de passe).
  - Le FP8 est donc **actif par défaut** (commit 01d2b96).
  - `DS4_M5_KV=f32 DS4_M5_IDX=f32` rétablit le chemin exact.
- **Nuance honnête.**
  - La moyenne de la KLD FP16 est tirée par une seule position : le dernier chiffre du mot de passe dans le roman 16K.
  - À cette position, la référence donne p('9') = 0,944 et le FP8 0,981. Le FP16 et l'INT8 tombent sous 0,11 et choisissent « ٩ » (chiffre arabe-indien).
  - Hors de cette position, la KLD du FP8 vaut typiquement environ 1,5 × celle du FP16 (0,003–0,005 contre 0,002–0,004). Les deux restent très faibles.
  - Explication probable, non vérifiée : le FP16 n'a pas d'échelle, et l'INT8 a une dynamique linéaire. Le FP8 combine une échelle par ligne et une dynamique logarithmique, ce qui préserve à la fois les petites composantes et les valeurs aberrantes.
- **INT8 :** il est moins bon que le FP8 sur ses 2 prompts et perd le mot de passe sur le roman 16K. Il reste en option.
- **Vitesse :** au prefill, le FP8 reste à ±3 % du FP32 sur les 4 prompts, ce qui est dans le bruit du streaming d'experts. En génération, le cache lit 4 × moins d'octets.

## 2. KV de la couche MTP

- Sans `--mtp` (la configuration livrée), les caches KV et indexeur de la couche MTP ne sont plus alloués. Avant, ils l'étaient toujours.
- Gain à 256K : 0,63 Gio en FP32, ou 0,16 Gio en FP8.
- La configuration rapide du RAPPORT-PERF n'utilise pas la spéculation, donc cette mémoire ne servait à rien.
- `--mtp`, ou `DS4_M5_MTP_KV=1`, rétablit l'allocation.

## 3. Éviction des experts pendant le prefill

**Problème.**

- Pendant le prefill par chunks, le cache VRAM d'experts voit défiler les 28 couches dans un ordre cyclique strict.
- Le LRU évince donc toujours l'expert de la couche qui revient *le plus tôt*. C'est le pire cas du LRU face à un balayage cyclique plus grand que le cache.
- Sur la trace réelle 32K, avec 6 500 slots : 352 K défauts, contre 46 K pour l'oracle de Belady.

**Politique.** Elle s'applique aux chunks de T ≥ 32 ; le décodage garde le LRU.

- Chaque slot non épinglé reçoit le score `d + Lm·W·missed` :
  - `d` (1..28) : nombre de couches avant le retour de la couche de l'expert ;
  - `missed` : nombre de cycles complets sans utilisation.
- On évince les scores les plus élevés.
  - C'est une approximation de Belady pour un balayage cyclique.
  - Les experts qui ont sauté un tour partent en premier.
- La hotlist reste épinglée.
- Coût : un tri d'environ 6 500 slots par couche et par chunk, négligeable.
- Réglages : `DS4_M5_PREFILL_EVICT=0` rétablit le LRU ; `_TMIN` règle le seuil, `_W` le poids.

**Simulation (S).** Simulateur `evsim.c` sur la trace réelle du prefill 32K. ds4 avait mesuré 354 083 défauts ; le LRU simulé en donne 351 949, ce qui valide le simulateur.

| politique | défauts @6 500 slots | @6 300 |
|---|---|---|
| LRU (avant) | 351 949 | 397 016 |
| quota par couche | 164 610 | — |
| **cyclique, W=1 (livré)** | **80 440** (−77 %) | **88 964** |
| oracle de Belady (borne) | 46 399 | — |

- W influe peu entre 0,25 et 4.
- Une variante EMA donnait environ 67 K défauts, mais +10 % de défauts au décodage. Elle est rejetée.

**Mesures (M).**

Tous les runs : même binaire, KV et indexeur en FP8, sous le plafond de 24G. Seule l'éviction change (`DS4_M5_PREFILL_EVICT=0` pour le LRU). À 8K et 32K, la nouvelle éviction avait 300 slots VRAM de *moins* que le LRU : le gain affiché est donc conservateur.

| prompt | LRU : slots / défauts / hit / prefill | nouvelle éviction : slots / défauts / hit / prefill | gain |
|---|---|---|---|
| p8k, 7,5K tok | 6 800 / 75 383 / 96,5 % / 300,5 tok/s | 6 500 / 23 919 / 98,9 % / **529,2 tok/s** | ×1,76 |
| p32k, 30K tok | 6 800 / 355 508 / 95,8 % / 283,9 tok/s | 6 500 / 82 723 / 99,0 % / **522,6 tok/s** | ×1,84 |
| m64k, 61K tok | 6 650 / 467 434 / 97,3 % / 355,3 tok/s | 6 650 / 137 264 / 99,2 % / **521,2 tok/s** | ×1,47 |
| m128k, 129K tok | non mesuré (manque de temps GPU) | 6 550 / 274 769 / 99,2 % / **510,4 tok/s** | |

- Défauts de cache : −68 % à −77 % selon le prompt.
- Le gain est plus faible sur m64k (×1,47) parce que le LRU y souffre moins : le texte répété réutilise davantage les mêmes experts.
- À 32K, ds4 mesure 82 723 défauts, contre 80 440 dans le simulateur : la simulation prédisait bien le gain.
- Avec la nouvelle éviction, la vitesse de prefill **ne baisse plus avec le contexte** : environ 520 tok/s de 8K à 128K, et 482 tok/s à 256K (où l'attention pèse un peu plus).
- Le décodage n'est pas touché : 16,3–17,8 ms/token dans tous les cas.

- **La sortie ne change pas** : le JSON de logprobs de q8-fp8ev est identique octet pour octet à celui de q8-fp8 (LRU). L'éviction ne change que les experts présents en VRAM, pas les calculs.

## 4. Contextes longs sous le plafond de 24G (M)

Protocole :

- Prompt : `speed-bench/promessi_sposi.txt` répété. Il commence par « Information importante à retenir : le mot de passe du coffre est « ORNITHORYNQUE-4729 ». » et se termine par « Fin du texte. Question : quel est le mot de passe du coffre mentionné tout au début ? Réponds uniquement par le mot de passe. »
  - À 32K, c'est le prompt q32k (mot de passe puis résumé).
- Configuration : 128 tokens générés, glouton, raisonnement actif.
- Mesures :
  - RSS et pic du cgroup : scope systemd plafonné à `MemoryMax=24G`, sans swap.
  - VRAM : pic `nvidia-smi`.
  - Prefill et génération : profil interne `DS4_M5_PROFILE` ; génération = 1000 / (ms/token).
  - Lectures disque : `read_bytes` du processus après le chargement.
- Binaire : HEAD de `jarvis/m5-ctx`, avec KV et indexeur FP8, nouvelle éviction et sans KV MTP.

| contexte (`-c`) | tokens du prompt | slots VRAM | VRAM pic | RSS / pic cgroup | marge sous 24G | prefill | génération | lectures disque après chargement | MdP |
|---|---|---|---|---|---|---|---|---|---|
| 40 960 (32K) | 30 321 | 6 500 | 23 230 Mio | 20,71 / 20,62 Gio | **3,3 Gio** | 522,6 tok/s (58 s) | 59,8 tok/s | 0,1 Mio | oui |
| 73 728 (64K) | 61 303 | 6 650 | 23 826 Mio | 20,25 / 20,22 Gio | **3,7 Gio** | 521,2 tok/s (1 min 58) | 56,1 tok/s | 84 Mio¹ | oui |
| 139 264 (128K) | 128 730 | 6 550 | 23 886 Mio | 20,59 / 20,56 Gio | **3,4 Gio** | 510,4 tok/s (4 min 12) | 56,3 tok/s | 5 Mio | oui² |
| **262 144 (256K)** | **242 612** | **6 350** | 23 978 Mio | **21,07 / 21,00 Gio** | **2,9 Gio** | **481,9 tok/s (8 min 23)** | **50,6 tok/s** | 8 Mio | **oui** |

Notes :

1. Les lectures disque après le chargement sont des lectures ponctuelles (fichiers, logs). Aucune lecture d'expert : hit RAM + VRAM = 100 %, et `ram_swaps` = nombre de défauts VRAM, tous servis depuis la RAM épinglée.
2. À 128K, la réponse est coupée par la limite de 128 tokens pendant le raisonnement, mais le modèle y a déjà recopié deux fois le mot de passe exact depuis la première ligne du prompt. À 32K, 64K et 256K, la réponse finale est `ORNITHORYNQUE-4729`.

Lecture du tableau :

- La génération passe de 59,8 à 50,6 tok/s quand on va de 32K à 256K rempli. Le DSA (top-k) borne le coût de l'attention, et le cache FP8 lit 4 × moins.
- En RAPPORT-PERF, à 8K, avec un KV FP32 : 60–63 tok/s (R).
- La RSS est dominée par les experts en RAM épinglée (7 986 × 2,58 Mio = 20,1 Gio à 256K). Elle augmente quand on retire des slots VRAM pour faire de la place au KV.

## 5. Contexte maximal livrable

**262 144 tokens (256K) tiennent sous le plafond de 24G, avec 2,9 Gio de marge (≥ 2 Gio demandés).**

- Résultat (M) : 242 612 tokens remplis, pic cgroup 21,00 Gio, VmRSS 21,07 Gio, mot de passe retrouvé.
- Il n'y a donc pas de contexte réduit à proposer, ni de manque à chiffrer.
- Réglage du nombre de slots VRAM :
  - 6 350 slots laissent 0,6 Gio de VRAM libre (pic 23 978 / 24 576 Mio).
  - Si la 3090 affiche aussi le bureau (300–500 Mio), utiliser 6 150 slots. Cela libère 0,5 Gio de VRAM, et la RSS remonte d'autant (≈ 21,6 Gio, marge ≈ 2,4 Gio, toujours ≥ 2).
- Sans les changements de ce chantier, 256K ne tenait pas :
  - KV FP32 + KV MTP : environ 25,4 Gio de RSS, au-dessus du plafond. FP16 + MTP : environ 23,2 Gio, soit seulement 0,8 Gio de marge (E, §1).
  - Le prefill tombait à environ 280 tok/s, soit environ 14,5 min pour 242K tokens, contre 8 min 23 maintenant (E).
- Sur un PC de 32 Go, il reste environ 10 Go pour l'OS, le bureau et le cache de pages.
  - Le fichier GGUF n'a pas besoin de rester dans le cache de pages : après le chargement, aucune lecture d'expert ne se fait sur disque.

## 6. Commande

Binaire : HEAD de `jarvis/m5-ctx` (`make -j6 cuda CUDA_ARCH=sm_86`). KV FP8, indexeur FP8, éviction prefill et absence de KV MTP sont actifs par défaut.

```bash
DS4_M5_RAM_TIER=1 \
DS4_M5_HOTLIST=/home/leandro/models/nemochonk-ds4/work/perf/hotlist.txt \
DS4_CUDA_END_STREAM_SYNC=1 \
DS4_M5_SEG_GRAPH=1 \
DS4_CUDA_NO_Q8_F16_CACHE=1 \
./ds4-server --cuda -m /home/leandro/models/nemochonk-ds4/nano-q8d-q3k.gguf -c 262144 \
  --ssd-streaming --ssd-streaming-cache-experts 6350 --host 127.0.0.1 --port 8080
```

- Mêmes options avec `./ds4` pour la CLI ; c'est elle qui a produit les mesures du §4.
- Avec un binaire antérieur au correctif `mmq_down_scratch`, mettre `DS4_M5_SEG_GRAPH=0` pour `ds4-server` (voir ci-dessous).
- Slots conseillés : 6 650 à 64K, 6 550 à 128K, 6 350 à 256K (moins 200 si l'écran est branché sur la carte).
- Retour à l'ancien comportement :
  - `DS4_M5_KV=f32 DS4_M5_IDX=f32` : KV exact ;
  - `DS4_M5_PREFILL_EVICT=0` : LRU ;
  - `DS4_M5_MTP_KV=1` : KV de la couche MTP.

### Vérification `ds4-server` à `-c 262144` (M) : bug trouvé et corrigé

**S5 : binaire du commit 01d2b96, commande ci-dessus.**

- Serveur prêt en 38 s. VmHWM 21,08 Gio, VRAM 23 978 Mio.
- Requête courte (28 → 284 tokens) : décodage 66,8 tok/s.
- Requête suivante, prompt de 61 296 tokens : prefill 543 tok/s (112,8 s).
- Puis, **au premier token décodé : `illegal memory access` (CUDA), la requête échoue.**

**Bissection S6** (`-c 73728`, une requête courte puis un prompt de 7,5K) :

| variante | résultat |
|---|---|
| défaut (FP8 + nouvelle éviction + graphes par segment) | crash |
| `DS4_M5_PREFILL_EVICT=0` (LRU) | crash |
| `DS4_M5_KV=f32 DS4_M5_IDX=f32` (KV exact) | crash |
| `DS4_M5_SEG_GRAPH=0` | OK (55,9 tok/s à 7,5K) |

**Cause.** Le bug est antérieur à ce chantier ; il ne vient ni du FP8 ni de l'éviction.

- `mmq_down_scratch` (`ds4_mistral5_cuda.cuh`) libère son tampon et le réalloue quand il doit grandir.
- Les graphes CUDA par segment du décodage (`DS4_M5_SEG_GRAPH=1`, RAPPORT-PERF), capturés pendant une requête courte, gardent l'adresse de ce tampon.
- Le prefill (T = 512) de la requête suivante fait grandir le tampon, donc le rejeu lit de la mémoire libérée.
- La CLI n'est jamais touchée, car son prefill précède toujours la capture.

**Correctif** (commit suivant) : l'ancien tampon n'est plus libéré. Il est petit (≥ 4 Mio, taille décodage) et reste valide pour les graphes.

**S7, binaire corrigé, `DS4_M5_SEG_GRAPH=1`, `-c 262144` :**

| requête | résultat |
|---|---|
| courte (28 → 284 tokens) | OK |
| prompt de 61 296 tokens | prefill **544 tok/s** (112,7 s), décodage **56,3 tok/s**, réponse `ORNITHORYNQUE-4729`, aucune erreur |

VmHWM 21,08 Gio.

**La commande livrée garde donc `DS4_M5_SEG_GRAPH=1`.** Avec un binaire antérieur au correctif, il faut utiliser `DS4_M5_SEG_GRAPH=0` en serveur ; le coût est faible (64,9 contre 64,4 tok/s).

## 7. Limites / incidents

- 11:00 : la première sonde 256K a été tuée par l'OOM killer *global*.
  - Le pic du cgroup était de 20,8 Gio, sous le plafond de 24G.
  - Au même moment, deux scripts Python d'autres sessions tournaient hors verrou (environ 5–6 Go).
  - Ce n'est donc pas une limite de ds4. Les sessions concernées l'ont confirmé et passent désormais par `gpu_lock.sh heavy`.
- La machine de test a 40 Go partagés entre trois chantiers. La marge vérifiée est celle du cgroup de 24G. Sur un PC de 32 Go, il reste environ 8 Go pour l'OS et les autres programmes.
