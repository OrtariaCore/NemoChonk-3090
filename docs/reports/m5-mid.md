# Mistral 5 Nano : variante intermédiaire D-sélectif, et D8 qui tient finalement sous 24 Gio

*Jarvis, 18/12/2026, 09:30 → 10:25. Branche `jarvis/m5-mid` (depuis `jarvis/m5-pc32`), commits locaux, pas de push.*

- Cible : PC RTX 3090 24 Go + 32 Go de RAM, simulé par `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0`.
- **(M)** = mesuré ici ; **(R)** = repris d'un rapport précédent ; **(E)** = estimé.
- Scripts, logs, résultats bruts : `/home/leandro/models/nemochonk-ds4/work/mid/` (`s1.sh`, `s2.sh`, `bench.sh`, `lib.sh`, `summary.txt`, `runs/`).

## 0. Résultat en bref

1. **D-sélectif** (`nano-qsel-q3k.gguf`, 41,25 Gio) est construit et vérifié.
   - Qualité vs A : **91,0 % de top-1, KLD 0,0458**, 3/3 tâches de code.
   - Sous plafond 24G : **RSS 18,5 Gio**, 67 tok/s sur prompt court, 62 tok/s à 8K rempli, 57 tok/s à 32K rempli.
2. **Découverte en route : D8 tient aussi sous 24G**, avec une seule variable d'environnement : `DS4_CUDA_NO_Q8_F16_CACHE=1`.
   - Mesures : RSS 20,0 à 20,7 Gio, 70 tok/s court, 63 tok/s à 8K, 60 tok/s à 32K.
   - Qualité **92,6 % / KLD 0,0412**, re-mesurée ici avec le binaire courant, sous plafond et sans cache F16 : identique au rapport Q3, prompt par prompt.
3. **Pourquoi D8 ne démarrait pas à ≥ 6600 experts** (question du brief).
   - **En une phrase :** à 6600 slots, le pool d'experts (6600 × 2,578 Mio = 17,0 Gio) dépasse les **16,7 Gio de VRAM libres** après les denses Q8_0 (5,16 Gio), le contexte, le KV et les buffers, et surtout après **un cache F16 déquantifié des 58 shared experts Q8_0 (1,36 Gio)** que ds4 construit au chargement mais que les noyaux Mistral 5 ne lisent jamais.
     - Ces noyaux passent par MMQ (mat-vec Q8 à T ≤ 8, MMQ dense au-delà) ; cuBLAS F16 n'est qu'un repli.
     - Mesure : `DS4_M5_MEMDBG` de la session pc32 donne 17 168 contre 18 560 Mio libres avec et sans le cache.
   - La session pc32 était ensuite descendue directement à 5000 puis 4800 slots. Il restait alors 9500 à 9800 experts à épingler en RAM (24,0 à 24,8 Gio), d'où l'OOM.
   - Avec le cache, D8 aurait sans doute tenu vers ~6200 slots, pour ~21,5 Gio de RSS (E, non mesuré).
   - **Sans le cache, 6800 slots passent**, la RAM ne porte que 7536 experts (19,0 Gio), et **la sortie est identique octet pour octet** (`cmp` sur D-sélectif, 6800 contre 7400 slots).
4. **Recommandation : D8 + `DS4_CUDA_NO_Q8_F16_CACHE=1`** (§6). D-sélectif reste l'alternative pour les longs prompts ou une RAM plus serrée.

## 1. Ce qui a été ajouté

| Commit | Contenu |
|---|---|
| `1a34563` | `gguf-tools/mistral5_convert.py --dense-q8-pattern REGEX` : les projections denses (tenseurs qui auraient reçu `--quant`) dont le nom GGUF matche la regex (`re.search`) passent en Q8_0.<br>Les normes, routeurs et autres F32 ne sont jamais touchés.<br>L'option exige `--src` et `--quant q4_k` ou `q8_0` (seuls chemins denses rapides de mistral5 ; pas de Q5_K ni de Q6_K).<br>Sans l'option, rien ne change. |

Le binaire ds4 n'a pas été modifié : c'est celui de `8fa2c41`, qui inclut le patch wip pc32 « MTP off ⇒ experts de la couche MTP non chargés dans le tier RAM » (−512 experts, soit −1,29 Gio de RAM épinglée). `ds4-server` a été re-lié sur ce même `ds4.o`.

## 2. La recette D-sélectif

Regex utilisée (`work/mid/pattern.txt`) :

```
^(output\.weight|mtp\.[a-z_]+\.weight|blk\.[0-9]+\.(attn_(q|k|v|output)|idx_(wq_b|wk|weights)|ffn_(up|down)(_shexp)?|moe_(up|down)_proj)\.weight)$
```

| Groupe | Tenseurs | Type |
|---|---|---|
| `output` (sortie non liée) | 1 | **Q8_0** |
| 4 FFN denses (`ffn_up/down`) | 8 | **Q8_0** |
| 8 blocs MQA+DSA (`attn_q/k/v/output`, `idx_wq_b/wk/weights`) | 56 | **Q8_0** |
| 28 projections latentes MoE (`moe_up/down_proj`) | 56 | **Q8_0** |
| 28 shared experts (`ffn_up/down_shexp`) | 56 | **Q8_0** |
| MTP (eh_proj, attention, indexeur, latentes, shared) | 12 | **Q8_0** |
| `token_embd` | 1 | Q4_K |
| 32 blocs GDP (`gdp_q/k/v/decay/beta/gate/out`) | 224 | Q4_K |
| Experts routés (28 couches + MTP, up/down) | 58 | Q3_K (inchangés) |
| Normes, routeurs, convs, biais | 667 | F32 (inchangés) |

- Denses : 189 tenseurs Q8_0 (2,23 Gio) + 225 Q4_K (1,46 Gio). Résident GPU planifié par ds4 : **3,86 Gio**, contre 2,81 pour D et 5,16 pour D8.
- **Conversion** (M) : 547 s ; pic cgroup 11,3 Gio, dont 2,9 Gio anonymes (le reste est du cache de pages) ; 41,25 Gio, soit **+1,05 Gio vs D**, comme estimé.
- **Vérification du fichier écrit** (`work/mid/verify_qsel.py` → `verify-qsel.txt`) :
  - les 189 tenseurs Q8_0 sont **identiques octet pour octet** à ceux de D8 ;
  - les 225 Q4_K et les 667 F32 sont identiques à D ;
  - 6 piles d'experts Q3_K (blk.5, blk.22, MTP) sont identiques à D ;
  - `ALL OK: True`.
- Disque : 121 Go libres après conversion, E encore présent ; je n'ai rien supprimé.
- **Attention :** à 10:20, E (`nano-q8d-up_q3k-dn_mxfp4.gguf`, 47 Go) **n'est plus sur le disque** (168 Go libres). Il a été retiré entre 09:38 et 10:20 par autre chose que cette session. A, D et D8 sont intacts.

## 3. Tableau de synthèse

Toutes les mesures (M) sont faites sous `MemoryMax=24G MemorySwapMax=0`, avec la config optimisée : `DS4_M5_RAM_TIER=1`, hotlist, `DS4_CUDA_END_STREAM_SYNC=1`, `DS4_M5_SEG_GRAPH=1`, **plus `DS4_CUDA_NO_Q8_F16_CACHE=1`**.

- Protocole : qwen4 arrêté, un seul process ds4, 1 chauffe + 2 runs, `timeout 600`, `MemAvailable` ≥ 23 000 Mio vérifié avant chaque lancement (toujours 24 400 à 24 800 Mio).
- tok/s de décodage = 1000 / (ms/token du profil interne `DS4_M5_PROFILE`), comme dans RAPPORT-PERF. Prefill = profil interne.

| | A (réf.) | D | D8 | **D-sélectif** |
|---|---|---|---|---|
| Fichier | `nano-q8d-mxfp4` | `nano-q4d-q3k` | `nano-q8d-q3k` | `nano-qsel-q3k` |
| Taille | 51,38 Gio | 40,20 Gio | 42,54 Gio | **41,25 Gio** |
| Denses | Q8_0 | Q4_K | Q8_0 | Q8_0 sauf embd + GDP en Q4_K |
| Experts | MXFP4 | Q3_K | Q3_K | Q3_K |
| **Top-1 vs A** | 100 % | 89,6 % (R) | 92,6 % (R = M) | **91,0 %** (M) |
| **KLD vs A** | 0 | 0,0790 (R) | 0,0412 (R = M) | **0,0458** (M) |
| Tâches de code | 3/3 | 3/3 | 3/3 | **3/3** (M) |
| Slots VRAM (court / 8K / 32K) | — | 7800 / 7750 / — (R, hors plafond) | 6800 / 6800 / 6500 (M) | **7400 / 7300 / 7000** (M) |
| **RSS sous 24G** (court / 8K / 32K) | ne tient pas (E : ~27 Gio d'experts MXFP4 à épingler) | 18,7 Gio (R, hors plafond, experts MTP inclus) | **20,0 / 19,9 / 20,7 Gio** (M) | **18,5 / 18,7 / 19,5 Gio** (M) |
| Pic VRAM | — | 23,5 Go (R) | 23,8 à 24,0 Go | 23,9 à 24,1 Go |
| **tok/s court** (256 tok) | — | 63–64 (R) | **70,5 / 69,4** (M) | **66,7 / 66,7** (M ; chauffe 66,8) |
| **tok/s 8K rempli** (7497 tok) | — | 52–57 (R) | 63,1 (M, 1 run) | **62,0 / 62,0** (M ; chauffe 61,8) |
| **tok/s 32K rempli** (30 301 tok) | — | non mesuré (64K : 49–51, R) | **60,6 / 60,2** (M ; chauffe 61,1) | **56,7 / 56,7** (M ; chauffe 56,0) |
| Fait retrouvé (8K / 32K) | — | oui / — (R) | oui / oui | **oui / oui** (3 runs chacun) |
| **Prefill 8K** | — | 539–565 tok/s (R) | 318 tok/s (M) | **452–454 tok/s** (M) |
| **Prefill 32K** | — | — | 287–288 tok/s (M) | **446–447 tok/s** (M) |

Remarques :

- **D-sélectif bat D en décodage** (67 contre 63–64 tok/s court, 62 contre 52–57 à 8K), malgré 400 slots VRAM de moins.
  - Les denses Q8_0 passent par le mat-vec Q8 dédié (`ds4_mmq_q8_0_dense_vec`), alors que le Q4_K dense passe par MMQ à T=1, premier poste du profil de D (~7,8 ms/token, RAPPORT-PERF §3).
  - **D8, tout en Q8, décode encore plus vite** (70 court, 61 à 32K), pour la même raison, appliquée aussi aux 32 blocs GDP.
- **Le prefill suit le nombre de slots VRAM** : D (7750) 540 > D-sélectif (7300) 452 > D8 (6800) 318 tok/s à 8K.
  - Le taux de hit en prefill passe de 98,1 % (D-sélectif) à 96,5 % (D8), et chaque miss est un swap RAM → VRAM.
  - À 32K, D8 met 105 s de prefill contre 68 s pour D-sélectif.
- Taux de hit en décodage court : D-sélectif 94,8 %, D8 93,5 %. Aucune lecture disque après chargement (`read_after_load` ≈ 0) ; swap du process : 0 Ko.
- Les slots ont été trouvés en partant de l'estimation et en descendant par pas de 100 :
  - **D-sélectif** : estimation 7400 = 7800 − 1,05 Gio / 2,578 Mio.
    - Avec le cache F16 : 7400 → 6900 échouent, **6800 passe**.
    - Sans le cache : **7400 passe du premier coup**.
    - 8K (ctx 12288) : 7400 échoue au prefill (`quantize failed: out of memory`, scratch MMQ), 7300 passe.
    - 32K (ctx 40960) : 7100 échoue au décodage (capture du graphe de segment en OOM), 7000 passe.
  - **D8** : estimation 6800 (D-sélectif − 1,30 Gio de denses supplémentaires) ; **6800 passe** (court, 8K). À 32K : 6500 (estimé −300), passe.

## 4. Qualité (méthode du rapport Q3, à l'identique)

- Ids de référence de A : `work/ref-ids-{1..4}.txt`, 4 prompts FR / code / raisonnement / FR2, 128 tokens, `--nothink`, ctx 4096.
- Teacher forcing (`DS4_LOGPROBS_FORCE`), top-20 + bucket résiduel.
- Calcul : `work/kld.py A Dsel`, logprobs dans `work/runs/Dsel-lp*.json`.
- D-sélectif joué avec la config optimisée, sous plafond, 7400 slots.

| Prompt | D (R) | D8 (R) | **D-sélectif (M)** |
|---|---|---|---|
| 1 FR | 0,109 | 0,055 | **0,058** (top-1 91,4 %) |
| 2 code | 0,068 | 0,036 | **0,041** (89,8 %) |
| 3 raisonnement | 0,049 | 0,022 | **0,025** (95,3 %) |
| 4 FR2 | 0,090 | 0,052 | **0,059** (87,5 %) |
| **Moyenne** | 0,0790 / 89,6 % | 0,0412 / 92,6 % | **0,0458 / 91,0 %** |

- **D-sélectif récupère 88 % de l'écart de KLD entre D et D8** ((0,0790 − 0,0458) / (0,0790 − 0,0412)) en ne passant que 189 tenseurs sur 414 en Q8_0.
  - Les 32 blocs GDP et `token_embd` restés en Q4_K expliquent le reste.
- Tâches de code (`is_palindrome`, `merge_intervals`, `roman_to_int`, `-n 1500`, tests Python) : **3/3 PASS**, à ~66 tok/s.
- **Contrôle du binaire courant** (M, `s2.sh`) : D et D8 rejoués avec le même protocole que D-sélectif (binaire `8fa2c41`, config optimisée, sous plafond, sans cache F16).
  - D8 : 92,6 % / **0,0412** (par prompt 0,055 / 0,036 / 0,022 / 0,052).
  - D : 89,6 % / **0,0790** (0,109 / 0,068 / 0,049 / 0,090).
  - Les valeurs du rapport Q3 sont reproduites **à la 4e décimale**. Les quatre colonnes sont donc comparables, et les optimisations perf (tier RAM, graphes de segments, attention v3, cache F16 coupé) ne changent pas la qualité.

## 5. Mémoire sous plafond PC 32 Go

| | D-sélectif court (7400) | D-sélectif 32K (7000) | D8 court (6800) | D8 32K (6500) |
|---|---|---|---|---|
| Experts en VRAM | 18,63 Gio | 17,62 Gio | 17,12 Gio | 16,37 Gio |
| Experts en RAM épinglée | 6936 (17,46 Gio) | 7336 (18,47 Gio) | 7536 (18,97 Gio) | 7836 (19,73 Gio) |
| **RSS (VmHWM)** | **18,45 Gio** | **19,46 Gio** | **19,96 Gio** | **20,71 Gio** |
| Pic cgroup | 18,33 Gio | 19,35 Gio | 19,85 Gio | 20,71 Gio |
| Marge sous 24 Gio | 5,5 | 4,5 | 4,0 | 3,3 |
| OOM / swap du process | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

- Sur un vrai PC de 32 Go, il reste pour l'OS et le bureau ~13,5 Gio avec D-sélectif, ~12 Gio avec D8 (E).
- **Sans `DS4_CUDA_NO_Q8_F16_CACHE=1`**, D-sélectif tombe à 6800 slots, soit RSS 20,0 Gio (M, même RSS que D8 avec le flag).
  - Pour D8 sans le flag, il faudrait ~6200 slots, soit ~21,5 Gio de RSS (E). Ce point n'a pas été mesuré : la session pc32 avait sauté de 6600 à 5000.

## 6. Recommandation pour PC 3090 + 32 Go

**Prendre D8 (`nano-q8d-q3k.gguf`) avec `DS4_CUDA_NO_Q8_F16_CACHE=1`.**

| Critère | D8 + flag | D-sélectif + flag | Gagnant |
|---|---|---|---|
| Fidélité vs A | 92,6 % / KLD 0,041 | 91,0 % / 0,046 | D8 |
| Décodage court / 8K / 32K | 70 / 63 / 60 tok/s | 67 / 62 / 57 tok/s | D8 |
| Prefill 8K / 32K (CLI) | 318 / 288 tok/s | 452 / 446 tok/s | D-sélectif (+42 à 55 %) |
| RSS max mesuré | 20,7 Gio (32K) | 19,5 Gio (32K) | D-sélectif (−1,2 Gio) |
| Taille disque | 42,54 Gio | 41,25 Gio | D-sélectif |

Pourquoi D8 :

- C'est le meilleur des deux sur la qualité **et** sur le décodage.
- Il tient sous 24 Gio avec ≥ 3,3 Gio de marge à 32K, et ≥ 4 Gio à 8K.
- Ce que le brief cherchait en introduisant un entre-deux (« D8 ne tient pas ») **n'était dû qu'au cache F16 inutile**.

Quand prendre D-sélectif à la place :

- si l'usage est dominé par de longs prompts (RAG, gros fichiers), car le prefill est 1,4 à 1,5× plus rapide en CLI ;
  - via `ds4-server`, D8 a toutefois fait 490 tok/s de prefill sur 8K (§7) ;
- ou si le PC doit garder ~1,2 à 1,5 Gio de RAM de plus pour d'autres applications.

**Dans les deux cas**, il faut `DS4_CUDA_NO_Q8_F16_CACHE=1` :

- c'est sans effet sur la sortie (identique octet pour octet) ;
- cela rend 1,36 Gio de VRAM au cache d'experts ;
- sans ce flag, D8 ne démarrait pas à ≥ 6600 slots dans la session pc32 ;
- le passer par défaut dans ds4 pour mistral5 serait un petit patch à faire, mais ce n'est pas fait ici.

Ne pas activer `--mtp` sur le PC sans re-mesurer : le tier RAM rechargerait les 512 experts MTP, soit +1,29 Gio, ce qui donnerait ~22 Gio de RSS à 32K (E).

## 7. Commande serveur exacte

**Recommandée : D8, ctx 8192.** Vérifiée à 10:12 sous `MemoryMax=24G MemorySwapMax=0`, sur le port 18089.

```sh
cd /home/leandro/src/ds4-m5
DS4_M5_RAM_TIER=1 \
DS4_M5_HOTLIST=/home/leandro/models/nemochonk-ds4/work/perf/hotlist.txt \
DS4_CUDA_END_STREAM_SYNC=1 \
DS4_M5_SEG_GRAPH=1 \
DS4_CUDA_NO_Q8_F16_CACHE=1 \
./ds4-server --cuda -m /home/leandro/models/nemochonk-ds4/nano-q8d-q3k.gguf -c 8192 \
  --ssd-streaming --ssd-streaming-cache-experts 6800 --host 127.0.0.1 --port 8080
```

Résultat de la vérification (M) :

- serveur prêt en 37 s ;
- 2 requêtes de 256 tokens sur prompt court : 3,8 s chacune, **décodage 70,8 et 71,5 tok/s** ;
- 1 requête de 7490 tokens (prompt 8K avec fait) : prefill **490 tok/s** (15,3 s), décodage 64 tok/s, fait retrouvé ;
- VmHWM 19,94 Gio, VRAM 23 878 Mio, aucun OOM.

Variantes :

- **Contexte 32K** : `-c 40960 --ssd-streaming-cache-experts 6500`. Validé en CLI à 32K rempli : RSS 20,7 Gio, 60 tok/s. Le serveur n'a pas été testé à 32K.
- **D-sélectif** : `-m /home/leandro/models/nemochonk-ds4/nano-qsel-q3k.gguf --ssd-streaming-cache-experts 7300` (ctx 8192 ; validé en CLI à 8K rempli), ou `-c 40960 ... 7000` pour 32K. Le serveur n'a pas été testé avec D-sélectif.
- Sur le PC cible, copier `hotlist.txt` à côté du modèle et adapter le chemin.
- Garder ≥ 0,5 Gio de VRAM libre (aucun autre process sur le GPU) : 7400 slots en 8K et 7100 en 32K ont échoué par OOM au prefill ou à la capture de graphe.

## 8. Limites

- Qualité : 512 positions sur 4 prompts. L'écart D8 / D-sélectif (KLD 0,041 contre 0,046, top-1 92,6 contre 91,0 %) est petit mais se retrouve sur chacun des 4 prompts.
- La vitesse de A n'est pas mesurable sous 24G : ses experts MXFP4 (3,19 Mio chacun) ne tiennent pas en VRAM + 24 Gio de RAM (E).
- Le 8K de D8 n'a qu'un run (pas de chauffe dédiée ; le run court précédent sert de chauffe du cache de pages).
- Le plafond simule la RAM, pas un disque de PC : le chargement initial (~40 s, 41–43 Gio lus) dépend du SSD.
- L'économie du cache F16 est un réglage d'environnement : elle n'est pas activée par défaut dans ds4. Le défaut reste inchangé pour les autres modèles, qui l'utilisent peut-être.

## 9. Résumé (8 lignes)

1. Ajouté : `mistral5_convert.py --dense-q8-pattern REGEX` (`1a34563`), qui promeut en Q8_0 les denses choisis par regex au-dessus de `--quant q4_k`.
2. D-sélectif `nano-qsel-q3k.gguf` : 41,25 Gio (+1,05 Gio vs D), 189 tenseurs Q8_0 identiques à D8 et le reste identique à D (vérifié octet par octet).
3. Qualité vs A : D-sélectif 91,0 % / KLD 0,0458, 3/3 code ; il récupère 88 % de l'écart D → D8 (D 89,6 % / 0,079, D8 92,6 % / 0,041, re-mesurés à l'identique).
4. Sous 24G : D-sélectif 7400 slots, RSS 18,5 à 19,5 Gio ; 67 / 62 / 57 tok/s (court / 8K / 32K) ; prefill ~450 tok/s ; fait retrouvé à 8K et 32K.
5. D8 refusait ≥ 6600 slots parce qu'un cache F16 des shared experts Q8_0 (1,36 Gio de VRAM), que les noyaux mistral5 ne lisent jamais, ne laissait que 16,7 Gio pour le pool. La session pc32 était alors descendue à 5000, avec trop d'experts à épingler en RAM, d'où l'OOM.
6. Avec `DS4_CUDA_NO_Q8_F16_CACHE=1` (sortie identique), D8 tient : 6800 slots, RSS 20,0 à 20,7 Gio, 70 / 63 / 60 tok/s, prefill 290 à 320 tok/s en CLI (490 via le serveur).
7. **Recommandation PC 3090 + 32 Go : D8 + `DS4_CUDA_NO_Q8_F16_CACHE=1`, 6800 slots à 8K (6500 à 32K)**. Le serveur a été vérifié sous plafond : 71 tok/s, 19,9 Gio.
8. D-sélectif reste l'alternative pour les longs prompts (prefill 1,4 à 1,5× plus rapide) ou pour 1,2 Gio de RAM en moins. Attention : E a disparu du disque entre 09:38 et 10:20, sans que cette session l'ait supprimé.
