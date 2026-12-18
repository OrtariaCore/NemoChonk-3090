# Mistral 5 Nano en Q3 dans ds4 : experts Q3_K, variantes A / D / D8 / E

*Jarvis, 18/12/2026, 00:15 → 02:20. Branche `jarvis/m5-q3k` (non poussée).*

Conventions :
- **(M)** = mesuré sur la machine (RTX 3090 24 Go, 40 Go de RAM dont ~20 Go pris par les autres services, swap 4 Go plein, disque virtuel QEMU) ;
- **(E)** = estimé / extrapolé.

La partie A (convertisseur MXFP4 natif, preuve du repack bit-exact) est dans `RAPPORT.md`.

## 1. Ce qui a été ajouté

| Commit | Contenu |
|---|---|
| `998ffa8` | **Q3_K comme type d'expert routé Mistral 5** :<br>• `ds4.c` : listes de types, 110 octets par bloc de 256 ;<br>• CUDA : MMVQ (T ≤ 8) et MMQ (prefill) via le code ggml vendorisé `vec_dot_q3_K_q8_1` / `mul_mat_q<Q3_K>`, branchés dans `m5_try_mxfp4_mmq_up/down` par table de fonctions ;<br>• repli générique `qwen4_cuda::value<11>`.<br>**Quantifieur Q3_K** dans `gguf-tools/quants.c` (port de ggml, plus la référence `ds4q_dequantize_q3_k_row`).<br>`mistral5_convert.py --expert-quant q3_k`.<br>`DS4_LOGPROBS_FORCE=fichier` : dump de logprobs en *teacher forcing*.<br>Test `tests/test_cuda_m5_q3k` (`make test-cuda-m5-q3k`). |
| `f78d94f` | Lookup de l'embedding K-quant (D avait un `token_embd` Q4_K décodé à 0, ce qui donnait des `<unk>`).<br>Double free corrigé dans le dump forcé.<br>Témoin MXFP4 ajouté dans le test. |
| `83c51cf` | **Patch vitesse** `DS4_M5_SSD_CHUNK_KB=256` : lectures SSD des experts manqués découpées en morceaux et parallélisées sur 8 threads (`DS4_M5_SSD_THREADS`). Désactivé par défaut. |
| `44295d9` | `DS4_M5_SSD_PIN=1` : buffer de staging des misses verrouillé en mémoire (`cudaHostRegister`). Désactivé par défaut. |

### Preuve de justesse (M)

1. **Quantifieur vs ggml.** Comparaison avec `quantize_row_q3_K_ref` de `libggml-base` (build llama.cpp local), sur 3000 lignes × 4096 (48 000 blocs) de poids réels : **0 ligne différente**, en quantification comme en déquantification (`work/xcheck_q3k.txt`).
   - Le mode pondéré `w2` (importance x²) a aussi été testé sur des experts réels de 6 couches.
   - RMSE relative up/down : `ref` 0,1528 / 0,1547, contre `w2` 0,1556 / 0,1577.
   - Le chemin de référence est donc gardé.
2. **Noyau vs `quants.c`** (`work/kernel_test.txt`, PASS).
   - Chemin générique CUDA (`DS4_CUDA_MMQ=0`) : la déquantification, lue via une projection avec activations one-hot, donne **393 216 poids, 0 écart** avec `ds4q_dequantize_q3_k_row`.
   - Chemin MMVQ/MMQ de production, T = 1, 3, 16, 64 : la RMS relative vs une référence CPU fp64 vaut **0,0061 à 0,0065**.
   - C'est **identique au témoin MXFP4** (0,0061 à 0,0065) sur les mêmes poids. L'écart vient de la quantification Q8_1 des activations, commune aux deux chemins.
3. **GGUF écrits** (`work/verify-{D,D8,E}.txt`) : 28 tranches d'experts par fichier, y compris le MTP.
   - Chaque tranche est identique à une requantification fraîche de la source.
   - Les down MXFP4 de E sont bit-exacts vs la source.
4. **Bout en bout.**
   - Les 4 variantes répondent correctement en FR et en code.
   - Les 3 tâches de code passent.
   - Les sorties des binaires patchés (chunk/pin) sont **identiques octet pour octet** à la sortie non patchée, avec les mêmes hits/misses.

## 2. Tailles et durées de conversion (M)

Conversions sous `systemd-run`, MemoryMax=12G, source sur NFS.

| Variante | Fichier | Denses | Experts up / down | Taille | Durée | Pic mémoire |
|---|---|---|---|---|---|---|
| A | `nano-q8d-mxfp4.gguf` | Q8_0 | MXFP4 / MXFP4 (bit-exact) | 51,38 GiB | 1236 s | 6,2 GiB |
| D | `nano-q4d-q3k.gguf` | Q4_K | Q3_K / Q3_K | 40,20 GiB | 753 s | 5,3 GiB |
| D8 | `nano-q8d-q3k.gguf` | Q8_0 | Q3_K / Q3_K | 42,54 GiB | 691 s | 5,8 GiB |
| E | `nano-q8d-up_q3k-dn_mxfp4.gguf` | Q8_0 | Q3_K / MXFP4 | 46,96 GiB | 747 s | 5,2 GiB |

Disque libre après les quatre fichiers : 163 Go.

## 3. Tableau de synthèse

Protocole de vitesse :

```
DS4_M5_PROFILE=1 ds4 --cuda --ssd-streaming --ssd-streaming-cache-experts <fit> -c 8192 --temp 0 -n 256 -p "<prompt code CSV>"
```

- qwen4 arrêté, aucune conversion en parallèle.
- Valeurs données en r1 / r2 (après une chauffe) ; MTP = `--mtp --mtp-timing`.
- `<fit>` = plus grand nombre de slots sans aucun OOM. ds4 ne plafonne pas ce paramètre : une valeur trop grande provoque un OOM.
- « ds4 patché » = `DS4_M5_SSD_CHUNK_KB=256 DS4_M5_SSD_PIN=1`.

| | A (réf.) | D | D8 | E | llama.cpp IQ2_M |
|---|---|---|---|---|---|
| Taille | 51,38 GiB | 40,20 GiB | 42,54 GiB | 46,96 GiB | — |
| Slots (pool VRAM) | 5000 (15,6 GiB) | 7800 (19,6 GiB) | 6200 (15,6 GiB) | 5700 (16,1 GiB) | — |
| **tok/s ds4 de base** (M) | 8,58 / 10,21 | 10,40 / 12,07 | 12,83 / 12,83 | 12,49 / 12,51 | **20,1** (rappel historique, non re-mesuré) |
| tok/s ds4 de base + MTP (M) | 9,36 / 9,30 | 12,33 / 14,30 | 11,52 / 12,42 | 10,96 / 12,07 | — |
| **tok/s ds4 patché** (M) | 15,42 / 17,08 | 17,27 / 17,76 ¹ | 17,05 / 17,65 | 17,58 / 17,78 | — |
| tok/s ds4 patché + MTP (M) | 14,46 / 16,60 | 18,41 ¹ | 15,91 / **19,29** | 13,61 / 17,12 | — |
| Prefill (prompt de 36 tokens) | 3,2 à 4,8 | 3,5 à 5,1 | 4,3 à 5,2 | 3,8 à 4,8 | — |
| Hit rate (sans / avec MTP) | 87,8 % / 88,1 % | 90,1 % / 91,2 % | 88,9 % / 90,2 % | 89,8 % / 88,6 % | — |
| Acceptation MTP | 69,5 % | 69,5 % | 63,5 % | 80,3 % | — |
| VRAM max | 23,5 Go | 23,9 Go | 23,5 Go | 24,0 Go | — |
| RAM système ² | ~20 Go utilisés, ~17 Go de cache, 2 à 3,7 Go libres, swap 4/4 Go | idem | idem | idem | — |
| **Accord top-1 vs A** (M) | 100 % | 89,6 % | 92,6 % | **93,0 %** | — |
| **KLD moyen vs A** (M) | 0 (plancher : 0,0000) | 0,0790 | 0,0412 | **0,0301** | — |
| Tâches de code (greedy) | 3/3 | 3/3 | 3/3 | 3/3 | — |

¹ Série dédiée à D (`Dck`/`Dpin`) : r1/r2 de 17,27/17,76 en chunk seul, 17,00/16,41 en chunk + pin, 18,41 avec MTP. Dans la série finale, D, passé en dernier avec un cache de pages moins favorable, a fait 15,00 / 14,83 et 15,61 / 16,30 avec MTP. **L'écart de ±10 à 15 % d'un run à l'autre vient de l'état du cache de pages.** Entre D, D8 et E, les écarts de vitesse sont dans ce bruit.

² RSS du processus ds4 non isolé : mesure système `free` / `vmstat`. Lecture disque : 0,7 à 0,9 Go/s en moyenne, ~2 Go/s en pointe.

Méthode qualité :
- A génère 128 tokens en greedy (`--nothink`) sur 4 prompts (FR, code, raisonnement, FR) ;
- chaque variante est évaluée en *teacher forcing* sur exactement ces tokens (top-20 logprobs + bucket résiduel), soit 512 positions ;
- le plancher de bruit est A rejoué avec un autre nombre de slots : 100 % / 0,0000 ;
- les tâches de code sont `is_palindrome`, `merge_intervals` et `roman_to_int`, vérifiées par des tests Python (`-n 1500`, car Mistral 5 émet `[THINK]` même avec `--nothink`).

Détail du KLD par prompt :
- D8 : 0,055 / 0,036 / 0,022 / 0,052 ;
- E : 0,036 / 0,025 / 0,019 / 0,041 ;
- D : 0,109 / 0,068 / 0,049 / 0,090.

## 4. Ce qui limite la vitesse

1. **L'I/O des experts manqués** (M).
   - Avec 10 experts actifs sur 512 et 28 couches + MTP, on a ~28 à 39 misses par token à un hit rate de 88 à 91 %.
   - `io_ms` représente ~75 à 90 % du temps de prefill + génération.
   - Balayage de la taille du cache sur D avec le binaire de base :

     | Slots | tok/s | Misses/token |
     |---|---|---|
     | 2600 | 4,75 | 71 |
     | 5200 | 9,7 | 35 |
     | 7800 | 11 à 12 | 28 |

   - Le temps est linéaire en nombre de misses, à **~3 ms par miss**.
2. **Lectures en profondeur 1 dans ds4** (M, corrigé par le patch).
   - En décodage, il y a environ 1 miss par couche. Le chemin `n_miss == 1` faisait deux `pread` en série (up puis down), d'où ~0,8 à 0,9 Go/s alors que le disque monte à 2 Go/s.
   - Le découpage en morceaux parallèles fait passer le coût à **~2 ms par miss** : **+35 à 75 %** selon la variante (moyennes r1/r2 : A 9,4 → 16,3 ; D 11,3 → 17,5 ; D8 12,8 → 17,4 ; E 12,5 → 17,7 tok/s).
   - Le staging épinglé n'ajoute que ~4 %.
3. **Après patch, la latence domine, pas le débit** (M).
   - Le coût par miss est le même, ~2,0 ms, pour un expert MXFP4 de 3,3 Mo et un expert Q3_K de 2,7 Mo.
   - Chaque couche suit une séquence synchrone : routeur, copie top-k vers l'hôte, lecture disque, copie vers le GPU, calcul. Il n'y a aucun recouvrement entre couches.
   - C'est pour cela que **Q3_K n'accélère presque pas** : il réduit les octets, pas le nombre de misses. Le gain de hit rate est de +1 à 2 points seulement : avec 52 % des experts en VRAM, D est encore à 90 %, à cause de la longue traîne du routage.
4. **Le calcul n'est pas le goulot** (E).
   - Le temps hors I/O (temps total − io_ms) vaut ~12 à 17 ms par token.
   - Le plafond serait donc ~60 tok/s si les misses étaient gratuits.
5. **MTP** (M) : 63 à 80 % d'acceptation, mais chaque vérification ajoute ses propres misses (+5 à 25 %). Le gain est nul ou faible tant que l'I/O domine.
6. **Prefill** (M) : 3 à 5 tok/s. Il est aussi limité par l'I/O : l'union des experts de tous les tokens du prompt est chargée couche par couche. Un long prompt coûtera des minutes.
7. **Environnement** (M) : swap plein, ~17 Go de cache de pages partagés avec les autres services, disque virtuel QEMU (~2 Go/s en pointe).

## 5. Recommandation pour ≥ 30 tok/s à ~95 %

- **Qualité : garder les denses en Q8_0.** Ils ne pèsent que ~5 GiB et restent résidents en VRAM. Passer les denses en Q4_K (D) **double le KLD** (0,079 contre 0,041) pour seulement 2,3 GiB gagnés.
  - **E** (up Q3_K / down MXFP4 d'origine) est la meilleure : KLD 0,030, 93,0 % de top-1, 3/3, même vitesse que D8.
  - **D8** est l'option compacte : KLD 0,041, 92,6 %, 3/3, 42,5 GiB.
  - Les deux sont plausiblement dans la zone « ~95 % de la qualité » (E) : sur les tâches vérifiables, aucune perte n'a été mesurée. « 95 % » n'est pas une mesure directe.
- **Vitesse : il faut ≤ ~0,6 ms par miss en moyenne** (E), soit ~30 misses × 0,6 ms + ~15 ms de calcul ≈ 33 ms par token.
  1. **RAM (déterminant).** Servir les experts hors VRAM depuis la RAM plutôt que depuis le disque.
     - **Tier RAM épinglé exclusif** (patch ds4 à écrire) : il faut le complément du pool VRAM, soit **~22 GiB pour D8, ~26 GiB pour E**. Un miss coûterait alors ~0,2 à 0,4 ms (copie vers le GPU de 2,7 Mo à 8–16 Go/s, plus la synchronisation), soit **~35 à 45 tok/s** (E), avec un MTP enfin utile vers 50.
     - Sans patch, en ne comptant que sur le cache de pages, il faudrait le fichier d'experts entier en cache : ~38 à 42 GiB **libres**.
     - Concrètement : **passer la machine à 64 Go**, ou libérer ~24 à 28 Go pour ds4 en arrêtant d'autres services pendant l'usage.
  2. **Patchs ds4, par ordre de rendement :**
     - (a) lectures parallèles : **fait** (`DS4_M5_SSD_CHUNK_KB=256`) ;
     - (b) staging épinglé : **fait**, gain faible ;
     - (c) tier RAM épinglé exclusif avec LRU propre ;
     - (d) préchargement spéculatif des experts de la couche l+1, en appliquant son routeur à l'état caché de la couche l, avec les lectures sur un thread et des copies asynchrones sur un stream dédié, pour recouvrir l'I/O avec le calcul ;
     - (e) cache sensible à la fréquence (LFU / experts chauds épinglés) plutôt que LRU ;
     - (f) réduire le scratch MMQ dense, qui fait tomber le fit en OOM, pour agrandir le pool VRAM ;
     - (g) en prefill, streamer des couches entières en grosses lectures séquentielles.
  3. Sans RAM supplémentaire, (d) + (e) pourraient viser ~20 à 25 tok/s (E). **≥ 30 tok/s demande la RAM.**

## 6. Ce qui reste à faire / limites

- Les vitesses varient de ±10 à 15 % selon l'état du cache de pages, avec 2 runs par point. Les écarts entre D, D8 et E ne sont pas significatifs.
- La RSS de ds4 n'a pas été isolée.
- Le chiffre llama.cpp IQ2_M (20,1 tok/s) est historique et n'a pas été re-mesuré ici.
- Les patchs I/O sont désactivés par défaut : à activer via les variables d'environnement, ou à rendre défaut après validation.

## 7. Résumé (10 lignes)

1. Q3_K est maintenant un type d'expert routé Mistral 5 dans ds4 (MMVQ/MMQ CUDA + générique), et `q3_k` est disponible dans `mistral5_convert.py`.
2. Justesse : quantifieur bit-exact vs ggml (48 000 blocs) ; déquantification noyau = `quants.c` (0 écart sur 393 216 poids) ; MMQ/MMVQ au niveau du témoin MXFP4.
3. Conversions : A 51,4 GiB en 1236 s, D 40,2 GiB en 753 s, D8 42,5 GiB en 691 s, E 47,0 GiB en 747 s (pic ≤ 6,2 GiB).
4. Qualité vs A : E KLD 0,030 / 93,0 % de top-1, D8 0,041 / 92,6 %, D 0,079 / 89,6 % ; 3/3 tâches de code pour toutes les variantes.
5. ds4 de base : A 8,6 à 10,2 tok/s, D/D8/E ~10 à 13 tok/s ; MTP n'aide pas (le goulot est l'I/O).
6. Deux patchs ajoutés : lectures SSD parallèles par morceaux, puis staging épinglé ; sortie identique, **+35 à 75 %**.
7. Avec ces patchs, toutes les variantes sont à **15 à 18 tok/s, 19,3 avec MTP (D8)**, encore sous le 20,1 historique de llama.cpp IQ2_M.
8. Ce qui limite : ~30 misses par token, ~2 ms chacun, sur un chemin synchrone ; le calcul ne coûte que ~15 ms par token (estimé).
9. Pour ≥ 30 tok/s : 22 à 26 GiB de RAM libre pour un tier RAM d'experts (64 Go de RAM), plus le préchargement de la couche l+1 dans ds4.
10. À retenir : **E** pour la qualité, **D8** si la RAM manque ; garder les denses en Q8_0, activer `DS4_M5_SSD_CHUNK_KB=256 DS4_M5_SSD_PIN=1`.
