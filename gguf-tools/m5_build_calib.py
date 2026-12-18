#!/usr/bin/env python3
"""Build a diverse, >=350k-token Mistral 5 calibration dataset with strict
anti-leakage verification against the 32 release eval prompts and 26 tasks.

Outputs DS4_IMATRIX_PROMPT blocks rendered in Mistral 5 Tekken chat format.
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import os
import random
import re
import sys


import unicodedata


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def norm_compact_unicode(s: str) -> str:
    """Unicode-aware alphanumeric-only compact string (keeps Latin, accents, CJK, Kana, Hangul, Cyrillic, Arabic...)."""
    s = unicodedata.normalize("NFKC", s).casefold()
    return "".join(ch for ch in s if ch.isalnum())


def has_cjk_or_nonlatin(s: str) -> bool:
    for ch in s:
        if ord(ch) > 0x024F and ch.isalnum():
            return True
    return False


def word_ngrams(s: str, n: int = 6) -> set[str]:
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold(), flags=re.UNICODE)
    if len(words) < n:
        return {" ".join(words)} if len(words) >= 4 else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def char_ngrams(s: str, n_latin: int = 28, n_nonlatin: int = 10) -> set[str]:
    compact = norm_compact_unicode(s)
    out: set[str] = set()
    if len(compact) >= n_latin:
        for i in range(len(compact) - n_latin + 1):
            out.add(compact[i : i + n_latin])
    elif len(compact) >= 12:
        out.add(compact)
    # Extract contiguous non-Latin runs (CJK, Hiragana/Katakana, Cyrillic, Arabic, Greek...)
    for m in re.finditer(r"[^\u0000-\u024f]+", compact):
        run = m.group(0)
        if len(run) >= n_nonlatin:
            for i in range(len(run) - n_nonlatin + 1):
                out.add("NL:" + run[i : i + n_nonlatin])
        elif len(run) >= 6:
            out.add("NL:" + run)
    return out


def load_eval_corpora(prompts_dir: str, tasks_py: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Strictly load ALL 32 eval prompts and ALL 26 tasks; fail loudly if missing or count mismatch."""
    if not prompts_dir or not os.path.isdir(prompts_dir):
        raise RuntimeError(f"FATAL: eval prompts directory missing: {prompts_dir!r}")
    prompt_files = sorted(glob.glob(os.path.join(prompts_dir, "*.txt")))
    if len(prompt_files) != 32:
        raise RuntimeError(f"FATAL: expected 32 eval prompt files in {prompts_dir}, found {len(prompt_files)}")
    eval_prompts: list[tuple[str, str]] = []
    for p in prompt_files:
        txt = open(p, "r", encoding="utf-8").read()
        if not txt.strip():
            raise RuntimeError(f"FATAL: empty eval prompt file: {p}")
        eval_prompts.append((os.path.basename(p), txt))

    if not tasks_py or not os.path.isfile(tasks_py):
        raise RuntimeError(f"FATAL: eval tasks file missing: {tasks_py!r}")
    src = open(tasks_py, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=tasks_py)
    eval_tasks: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(nm in ("CODE_TASKS", "MATH_TASKS") for nm in names):
                val = ast.literal_eval(node.value)
                for item in val:
                    if isinstance(item, dict) and "prompt" in item:
                        eval_tasks.append((str(item.get("id", "task")), str(item["prompt"])))
    if len(eval_tasks) != 26:
        raise RuntimeError(f"FATAL: expected 26 eval tasks in {tasks_py}, parsed {len(eval_tasks)}")
    return eval_prompts, eval_tasks


def build_forbidden_sets(
    eval_prompts: list[tuple[str, str]], eval_tasks: list[tuple[str, str]]
) -> tuple[set[str], set[str]]:
    generic_skip = {
        "write a python function that takes",
        "write a python function that returns",
        "write a python function to compute",
        "write a function that takes a",
        "return the result as a float",
        "do not use any external libraries",
        "explain your reasoning step by step",
        "provide a clear and concise explanation",
        "return only a python code block",
    }
    w_ngrams: set[str] = set()
    c_ngrams: set[str] = set()
    for _, txt in eval_prompts + eval_tasks:
        for ng in word_ngrams(txt, 6):
            if ng not in generic_skip:
                w_ngrams.add(ng)
        for cg in char_ngrams(txt, n_latin=28, n_nonlatin=10):
            c_ngrams.add(cg)
    return w_ngrams, c_ngrams


def has_leak(text: str, forbidden_w: set[str], forbidden_c: set[str]) -> str | None:
    for ng in word_ngrams(text, 6):
        if ng in forbidden_w:
            return f"word6:{ng}"
    for cg in char_ngrams(text, n_latin=28, n_nonlatin=10):
        if cg in forbidden_c:
            return f"char:{cg}"
    return None


def independent_zero_leak_audit(
    out_path: str, prompts_dir: str, tasks_py: str
) -> dict[str, int]:
    """Completely independent verification pass against the written file:
    - Reloads all 32 eval prompts and 26 tasks directly from disk
    - Checks exact normalized full-text / 64-char slice containment (Unicode NFKC + casefold)
    - Checks compact Unicode 8-char CJK/non-Latin containment (covers ml4 Chinese & ml5 Japanese)
    - Checks compact Unicode 32-char containment across all scripts."""
    eval_prompts, eval_tasks = load_eval_corpora(prompts_dir, tasks_py)
    calib_raw = open(out_path, "r", encoding="utf-8").read()
    calib_norm = norm_text(calib_raw)
    calib_compact = norm_compact_unicode(calib_raw)

    checked_full = 0
    checked_slices = 0
    checked_nonlatin = 0

    for label, txt in eval_prompts + eval_tasks:
        nt = norm_text(txt)
        ct = norm_compact_unicode(txt)
        checked_full += 1
        if len(nt) >= 16 and nt in calib_norm:
            raise RuntimeError(f"AUDIT FAIL: full normalized eval text leaked ({label})")
        if len(ct) >= 16 and ct in calib_compact:
            raise RuntimeError(f"AUDIT FAIL: full compact eval text leaked ({label})")

        # Sliding 64-char slices on normalized text (catches partial copies of long1/long2/long3 & tasks)
        if len(nt) >= 64:
            step = 32
            for pos in range(0, len(nt) - 64 + 1, step):
                sl = nt[pos : pos + 64]
                checked_slices += 1
                if sl in calib_norm:
                    raise RuntimeError(f"AUDIT FAIL: 64-char normalized slice leaked ({label}): {sl!r}")

        # Sliding 8-char non-Latin (CJK/Kana/Cyrillic/etc.) check
        for m in re.finditer(r"[^\u0000-\u024f]+", ct):
            run = m.group(0)
            if len(run) >= 8:
                for pos in range(0, len(run) - 8 + 1, 2):
                    sub = run[pos : pos + 8]
                    checked_nonlatin += 1
                    if sub in calib_compact:
                        raise RuntimeError(f"AUDIT FAIL: 8-char non-Latin substring leaked ({label}): {sub!r}")
            elif len(run) >= 6:
                checked_nonlatin += 1
                if run in calib_compact:
                    raise RuntimeError(f"AUDIT FAIL: non-Latin substring leaked ({label}): {run!r}")

    return {
        "eval_prompts": len(eval_prompts),
        "eval_tasks": len(eval_tasks),
        "checked_full": checked_full,
        "checked_slices": checked_slices,
        "checked_nonlatin": checked_nonlatin,
    }


def render_m5(d: dict, cap_chars: int) -> str:
    s = "<s>"
    for m in d["messages"]:
        r = m["role"]
        c = m.get("content") or ""
        if r == "system":
            s += "[SYSTEM_PROMPT]" + c + "[/SYSTEM_PROMPT]"
        elif r == "user":
            s += "[INST]" + c + "[/INST]"
        elif r == "assistant":
            if m.get("reasoning"):
                s += "[THINK]" + m["reasoning"] + "[/THINK]"
            s += c
            if m.get("dsml"):
                s += "[TOOL_CALLS]" + m["dsml"]
            s += "</s>"
        elif r == "tool":
            s += "[TOOL_RESULTS]" + c + "[/TOOL_RESULTS]"
    return s[:cap_chars]


def build_extra_diverse_prompts() -> list[tuple[str, str, str]]:
    """Curated multilingual (FR/EN/DE/ES), math/reasoning, science, and chat
    prompts completely independent of the 32 eval prompts and 26 tasks."""
    items: list[tuple[str, str, str]] = [
        (
            "fr_prose_1",
            "fr_curated",
            "<s>[INST]Explique en détail le fonctionnement d'une centrale hydraulique de pompage-turbinage (STEP), ses avantages pour l'équilibrage du réseau électrique et ses limites géographiques et environnementales.[/INST]"
            "Une station de transfert d'énergie par pompage (STEP) repose sur deux bassins situés à des altitudes différentes, reliés par une conduite forcée équipée de groupes réversibles pompe-turbine. "
            "Lorsque la production électrique excède la consommation — par exemple lors d'un pic éolien nocturne ou solaire à midi — l'électricité excédentaire sert à pomper l'eau du bassin inférieur vers le réservoir supérieur, stockant l'énergie sous forme potentielle gravitationnelle E = m·g·h. "
            "À l'inverse, lors des pointes de demande, l'eau est turbinée vers le bassin inférieur, restituant en quelques dizaines de secondes plusieurs centaines de mégawatts au réseau avec un rendement aller-retour typique compris entre 75 % et 82 %. "
            "En France, la centrale de Grand'Maison dans l'Isère développe 1 800 MW et joue un rôle crucial dans la régulation de fréquence et la réserve primaire. "
            "Les principales contraintes sont la topographie (dénivelé suffisant et géologie étanche), le coût d'investissement initial élevé, l'acceptabilité locale liée à l'ennoiement de vallées et les variations rapides du niveau d'eau qui affectent la faune aquatique et les berges.</s>",
        ),
        (
            "fr_prose_2",
            "fr_curated",
            "<s>[INST]Compare les mécanismes juridiques de la responsabilité contractuelle et de la responsabilité délictuelle en droit civil français depuis la réforme de 2016.[/INST]"
            "En droit civil français, la responsabilité contractuelle sanctionne l'inexécution, le retard ou la mauvaise exécution d'une obligation issue d'un contrat valablement formé (articles 1231 et suivants du Code civil). "
            "Elle exige la preuve d'un manquement contractuel — dont la charge varie selon que l'obligation est de moyens ou de résultat — d'un préjudice prévisible au moment de la conclusion du contrat (sauf faute lourde ou dolosive) et d'un lien de causalité. "
            "La responsabilité extracontractuelle, anciennement délictuelle (articles 1240 et suivants), répare tout dommage causé à autrui hors lien contractuel : fait personnel fautif, fait des choses dont on a la garde, ou fait d'autrui. "
            "Le principe de non-cumul interdit à la victime d'un manquement contractuel d'invoquer le régime délictuel pour contourner une clause limitative de réparation ou une prescription spécifique, bien que les tiers puissent invoquer un manquement contractuel sur le terrain délictuel dès lors qu'il leur cause un dommage.</s>",
        ),
        (
            "fr_math_1",
            "math_curated",
            "<s>[INST]Démontre par récurrence que pour tout entier naturel n >= 1, la somme des cubes des n premiers entiers naturels vaut le carré de la somme des n premiers entiers, puis calcule la somme pour n = 25.[/INST]"
            "Notons P(n) la propriété : sum_{k=1}^{n} k^3 = (n(n+1)/2)^2.\n"
            "Initialisation (n = 1) : le membre de gauche vaut 1^3 = 1 ; le membre de droite vaut (1*2/2)^2 = 1. Donc P(1) est vraie.\n"
            "Hérédité : supposons P(n) vraie pour un entier n >= 1 fixé. Calculons la somme jusqu'à n + 1 :\n"
            "sum_{k=1}^{n+1} k^3 = (n(n+1)/2)^2 + (n+1)^3 = (n+1)^2 * [ n^2/4 + (n+1) ] = (n+1)^2 * (n^2 + 4n + 4)/4 = ((n+1)(n+2)/2)^2.\n"
            "Ainsi P(n+1) est vraie. Par le principe de récurrence, la formule est établie pour tout n >= 1.\n"
            "Application numérique pour n = 25 : n(n+1)/2 = 25 * 26 / 2 = 325, et 325^2 = (300 + 25)^2 = 90000 + 15000 + 625 = 105625.</s>",
        ),
        (
            "fr_math_2",
            "math_curated",
            "<s>[INST]Une urne contient 5 boules rouges, 4 boules bleues et 3 boules vertes. On tire simultanément 3 boules sans remise. Quelle est la probabilité d'obtenir exactement deux boules de la même couleur et une d'une autre couleur ?[/INST]"
            "L'urne contient au total 5 + 4 + 3 = 12 boules. Le nombre total de tirages simultanés de 3 boules est C(12, 3) = 12*11*10 / 6 = 220.\n"
            "Comptons les tirages favorables (2 boules d'une couleur, 1 d'une autre) :\n"
            "- 2 rouges et 1 non-rouge : C(5,2) * (4+3) = 10 * 7 = 70.\n"
            "- 2 bleues et 1 non-bleue : C(4,2) * (5+3) = 6 * 8 = 48.\n"
            "- 2 vertes et 1 non-verte : C(3,2) * (5+4) = 3 * 9 = 27.\n"
            "Total des cas favorables : 70 + 48 + 27 = 145.\n"
            "Vérification par le complémentaire : 3 boules de même couleur = C(5,3)+C(4,3)+C(3,3) = 10+4+1 = 15 ; 3 couleurs distinctes = 5*4*3 = 60 ; 15 + 60 + 145 = 220.\n"
            "La probabilité recherchée est donc 145 / 220 = 29 / 44 ≈ 0,6591.</s>",
        ),
        (
            "en_math_1",
            "math_curated",
            "<s>[INST]Find the eigenvalues and eigenvectors of the 3x3 real symmetric matrix A = [[4, 1, 1], [1, 4, 1], [1, 1, 4]], and compute det(A) and tr(A^2).[/INST]"
            "Notice that A = 3*I + J, where J is the 3x3 all-ones matrix (rank 1). "
            "The matrix J has eigenvalue 3 with eigenvector v1 = (1, 1, 1)^T (multiplicity 1) and eigenvalue 0 with eigenspace orthogonal to v1 (multiplicity 2), spanned by v2 = (1, -1, 0)^T and v3 = (1, 1, -2)^T. "
            "Shifting by 3*I adds 3 to every eigenvalue while preserving eigenvectors:\n"
            "- lambda_1 = 6, eigenvector (1, 1, 1)^T\n"
            "- lambda_2 = lambda_3 = 3, orthogonal eigenvectors (1, -1, 0)^T and (1, 1, -2)^T.\n"
            "Therefore det(A) = 6 * 3 * 3 = 54, and tr(A^2) = 6^2 + 3^2 + 3^2 = 36 + 9 + 9 = 54.</s>",
        ),
        (
            "en_sys_1",
            "systems_curated",
            "<s>[INST]Explain how Linux epoll edge-triggered (EPOLLET) differs from level-triggered mode, and describe the exact non-blocking read loop pattern required to avoid starvation and missed events.[/INST]"
            "In level-triggered mode (the default), epoll_wait returns a file descriptor whenever its kernel receive buffer is non-empty (or send buffer has space). "
            "In edge-triggered mode (EPOLLET), epoll_wait notifies user space only when the state transitions — for example, when new bytes arrive on a socket — and will not fire again until another transition occurs, even if unread bytes remain in the kernel buffer. "
            "Consequently, every EPOLLET descriptor must be configured with O_NONBLOCK and drained in a loop until read()/recv() returns -1 with errno == EAGAIN or EWOULDBLOCK (handling EINTR by retrying, and treating return value 0 as EOF). "
            "To prevent a single high-throughput connection from starving peers during the drain loop, production event loops cap the bytes processed per tick and re-queue the descriptor on a local ready list if the cap is reached before EAGAIN.</s>",
        ),
        (
            "de_prose_1",
            "multilang_curated",
            "<s>[INST]Erkläre kurz den Unterschied zwischen konvektiver, konduktiver und radiativer Wärmeübertragung mit jeweils einem technischen Beispiel.[/INST]"
            "Wärmeleitung (Konduktion) überträgt thermische Energie direkt durch Teilchenstöße und Gitterschwingungen innerhalb eines Festkörpers oder ruhenden Mediums, etwa vom Kupferboden eines Kochtopfs zum oberen Rand. "
            "Konvektion koppelt Wärmeleitung an eine makroskopische Fluidströmung — frei durch Dichteunterschiede oder erzwungen durch Pumpen und Lüfter, wie im Kühlkreislauf eines Verbrennungsmotors oder einer CPU-Wasserkühlung. "
            "Wärmestrahlung (Radiation) erfolgt über elektromagnetische Wellen ohne materielles Medium gemäß dem Stefan-Boltzmann-Gesetz proportional zu T^4, etwa bei der Abstrahlung von Wärme durch Satellitenradiatoren im Weltraum.</s>",
        ),
        (
            "es_prose_1",
            "multilang_curated",
            "<s>[INST]Describe cómo funciona el protocolo TLS 1.3 durante el apretón de manos (handshake) y por qué reduce la latencia respecto a TLS 1.2.[/INST]"
            "En TLS 1.3, el cliente envía en su primer mensaje ClientHello la lista de conjuntos de cifrado soportados junto con una o varias llaves públicas efímeras Diffie-Hellman (extensión key_share), anticipando el grupo que elegirá el servidor. "
            "El servidor responde en un único viaje de ida y vuelta (1-RTT) con ServerHello, su propia llave efímera, las extensiones cifradas, el certificado y el mensaje Finished. "
            "A diferencia de TLS 1.2 — que requería 2-RTT para negociar parámetros, intercambiar claves y activar el cifrado — TLS 1.3 elimina los algoritmos obsoletos sin secreto hacia adelante (RSA estático, RC4, SHA-1, CBC) y permite incluso reanudación 0-RTT mediante tickets de sesión PSK, con cautela frente a ataques de repetición.</s>",
        ),
        (
            "fr_chat_1",
            "chat_curated",
            "<s>[SYSTEM_PROMPT]Tu es un assistant technique rigoureux et concis.[/SYSTEM_PROMPT]"
            "[INST]Mon serveur PostgreSQL consomme trop d'I/O disque lors des checkpoints. Quels paramètres dois-je ajuster en priorité ?[/INST]"
            "Trois paramètres pilotent directement l'étalement et la fréquence des checkpoints :\n"
            "1. `max_wal_size` : augmente-le (ex. 4GB à 16GB selon ta charge d'écriture) pour espacer les checkpoints déclenchés par volume WAL.\n"
            "2. `checkpoint_timeout` : passe de 5min par défaut à 15min ou 30min afin de fusionner davantage d'écritures répétées sur les mêmes pages en mémoire partagée.\n"
            "3. `checkpoint_completion_target` : fixe-le à 0.9 (défaut depuis PG 14) pour lisser les fsync sur 90 % de l'intervalle.\n"
            "Active aussi `log_checkpoints = on` pour vérifier dans les journaux la proportion de checkpoints `time` vs `wal` et le temps de sync.</s>"
            "[INST]Et pour `shared_buffers` sur une machine dédiée de 64 Go de RAM ?[/INST]"
            "Démarre autour de 16 Go (25 % de la RAM) avec `effective_cache_size = 48GB`. Au-delà de 25-35 %, le coût de parcours des buffers sales lors des checkpoints et la double mise en cache avec le page cache Linux réduisent souvent le gain net, sauf si tout le jeu de travail actif tient intégralement dans `shared_buffers`.</s>",
        ),
        (
            "en_code_cuda",
            "code_curated",
            "<s>[INST]Explain warp-level reductions in CUDA using `__shfl_down_sync` and write a clean block-level sum reduction kernel for float arrays.[/INST]"
            "Warp shuffle instructions exchange registers directly between threads in the same 32-thread warp without touching shared memory. "
            "For a full-warp sum reduction:\n"
            "```cuda\n"
            "__device__ __forceinline__ float warp_sum(float v) {\n"
            "    for (int off = 16; off > 0; off >>= 1)\n"
            "        v += __shfl_down_sync(0xffffffffu, v, off);\n"
            "    return v;\n"
            "}\n"
            "__global__ void reduce_sum_kernel(const float *x, float *out, int n) {\n"
            "    __shared__ float warp_buf[32];\n"
            "    int tid = threadIdx.x;\n"
            "    int idx = blockIdx.x * blockDim.x + tid;\n"
            "    float v = (idx < n) ? x[idx] : 0.0f;\n"
            "    v = warp_sum(v);\n"
            "    if ((tid & 31) == 0) warp_buf[tid >> 5] = v;\n"
            "    __syncthreads();\n"
            "    if (tid < 32) {\n"
            "        int nwarps = (blockDim.x + 31) >> 5;\n"
            "        v = (tid < nwarps) ? warp_buf[tid] : 0.0f;\n"
            "        v = warp_sum(v);\n"
            "        if (tid == 0) atomicAdd(out, v);\n"
            "    }\n"
            "}\n"
            "```\n"
            "This avoids shared-memory bank conflicts inside each warp and needs only one `__syncthreads()` per block.</s>",
        ),
    ]
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-jsonl", default="gguf-tools/imatrix/dataset/prompts.jsonl")
    ap.add_argument("--eval-prompts-dir", default="/home/leandro/models/nemochonk-ds4/work/release/qual/prompts")
    ap.add_argument("--eval-tasks-py", default="/home/leandro/models/nemochonk-ds4/work/release/tasks/eval_tasks.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-chars", type=int, default=1_900_000, help="~450k tokens so a 350k-token cap never runs dry")
    ap.add_argument("--cap-chars", type=int, default=8000)
    ap.add_argument("--long-cap-chars", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    eval_prompts, eval_tasks = load_eval_corpora(args.eval_prompts_dir, args.eval_tasks_py)
    forbidden_w, forbidden_c = build_forbidden_sets(eval_prompts, eval_tasks)
    print(
        f"Loaded {len(eval_prompts)} eval prompts + {len(eval_tasks)} eval tasks "
        f"({len(forbidden_w)} Unicode 6-grams, {len(forbidden_c)} Unicode char windows)"
    )

    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    skipped_leaks = 0
    seen_ids: set[str] = set()

    with open(args.prompts_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            mode = d.get("mode", "nothink")
            cat = d["category"]
            # Use all nothink records + think records for eval_reasoning/algorithms/programming/general
            if mode == "think" and cat not in ("eval_reasoning", "algorithms", "programming", "general"):
                continue
            cap = args.long_cap_chars if cat == "long_context" else args.cap_chars
            rendered = render_m5(d, cap)
            leak = has_leak(rendered, forbidden_w, forbidden_c)
            if leak is not None:
                skipped_leaks += 1
                continue
            rec_key = f"{d['id']}_{mode}"
            if rec_key in seen_ids:
                continue
            seen_ids.add(rec_key)
            cat_key = f"{cat}_think" if mode == "think" else cat
            by_cat[cat_key].append({"id": rec_key, "cat": cat_key, "text": rendered})

    # Add curated multilingual/FR/math/chat prompts (also leak-checked!)
    for pid, cat, txt in build_extra_diverse_prompts():
        leak = has_leak(txt, forbidden_w, forbidden_c)
        if leak is not None:
            print(f"WARNING: curated prompt {pid} matched forbidden pattern {leak!r}, skipping!", file=sys.stderr)
            skipped_leaks += 1
            continue
        by_cat[cat].append({"id": pid, "cat": cat, "text": txt})

    rng = random.Random(args.seed)
    for v in by_cat.values():
        rng.shuffle(v)

    # Weighted round-robin so every domain (languages, reasoning, long_context, code, agent, curated FR/math)
    # is richly represented from the very start AND throughout the >=350k tokens!
    cat_weights = {
        "language": 3,
        "source": 3,
        "agent": 2,
        "eval_reasoning": 2,
        "eval_reasoning_think": 1,
        "translation": 2,
        "long_context": 1,
        "programming": 1,
        "algorithms": 1,
        "general": 1,
        "programming_think": 1,
        "algorithms_think": 1,
        "general_think": 1,
        "fr_curated": 1,
        "math_curated": 1,
        "systems_curated": 1,
        "multilang_curated": 1,
        "chat_curated": 1,
        "code_curated": 1,
    }
    cats = sorted(by_cat.keys())
    idx = {c: 0 for c in cats}
    selected: list[dict] = []
    total_chars = 0
    used_counts = collections.Counter()
    used_chars = collections.Counter()

    while total_chars < args.target_chars and any(idx[c] < len(by_cat[c]) for c in cats):
        progressed = False
        for c in cats:
            w = cat_weights.get(c, 1)
            for _ in range(w):
                if idx[c] >= len(by_cat[c]):
                    break
                rec = by_cat[c][idx[c]]
                idx[c] += 1
                selected.append(rec)
                n_ch = len(rec["text"])
                total_chars += n_ch
                used_counts[c] += 1
                used_chars[c] += n_ch
                progressed = True
                if total_chars >= args.target_chars:
                    break
            if total_chars >= args.target_chars:
                break
        if not progressed:
            break

    # Final independent anti-leakage verification pass on the written file
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in selected:
            f.write(f"===== DS4_IMATRIX_PROMPT {rec['id']} {rec['cat']} =====\n{rec['text']}\n")

    final_text = open(args.out, "r", encoding="utf-8").read()
    final_leak = has_leak(final_text, forbidden_w, forbidden_c)
    if final_leak is not None:
        raise RuntimeError(f"FATAL: leakage detected in output: {final_leak!r}")
    audit = independent_zero_leak_audit(args.out, args.eval_prompts_dir, args.eval_tasks_py)

    print(f"Wrote {args.out}: prompts={len(selected)} chars={total_chars} est_tokens~{total_chars // 4}")
    print(
        f"Skipped potential leaks: {skipped_leaks}; Independent zero-leak audit PASS: "
        f"{audit['eval_prompts']} prompts + {audit['eval_tasks']} tasks "
        f"(full={audit['checked_full']}, slices64={audit['checked_slices']}, nonlatin8={audit['checked_nonlatin']}, leaks=0)"
    )
    for c in sorted(used_counts):
        print(f"  {c:<22} n={used_counts[c]:>4}  chars={used_chars[c]:>8}  est_tok~{used_chars[c]//4:>7}")


if __name__ == "__main__":
    main()
