"""Vérificateurs déterministes. Aucune évaluation de code dans le processus hôte."""
import json
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
DICTIONARY = Path('/usr/share/dict/french')
CATS = ('python', 'maths', 'francais', 'json', 'long')
LABELS = ('Python', 'Maths et raisonnement', 'Français', 'Extraction JSON', 'Contexte long')


def parse_json(s):
    def reject(_):
        raise ValueError('constante invalide')
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError('clé dupliquée')
        return d
    return json.loads(s, object_pairs_hook=unique, parse_constant=reject)


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def conforms(v, s):
    """Sous-ensemble de JSON Schema utilisé dans tasks.jsonl."""
    kind = s['type']
    if isinstance(kind, list):
        return any(conforms(v, dict(s, type=k)) for k in kind)
    types = {'object': dict, 'array': list, 'integer': int,
             'boolean': bool, 'string': str, 'null': type(None)}
    if type(v) is not types[kind]:
        return False
    if kind == 'object':
        return (set(s['required']) <= v.keys() and
                (s['additionalProperties'] or v.keys() <= s['properties'].keys()) and
                all(conforms(v[k], sub) for k, sub in s['properties'].items() if k in v))
    if kind == 'array':
        return all(conforms(x, s['items']) for x in v)
    return True


def check_code(t, content):
    block = re.search(r'\x60{3}(?:python3?|py)?[ \t]*\r?\n(.*?)\x60{3}', content, re.I | re.S)
    code = block[1] if block else content
    payload = {'source': code, 'name': t['function'], 'args': [x[0] for x in t['tests']]}
    with tempfile.TemporaryDirectory(dir=ROOT) as wd, tempfile.TemporaryFile(dir=wd) as out:
        try:
            p = subprocess.run([sys.executable, '-ISB', str(ROOT / 'sandbox.py')],
                               input=json.dumps(payload).encode('ascii'),
                               stdout=out, stderr=subprocess.DEVNULL,
                               close_fds=True, timeout=4, start_new_session=True,
                               env={'LC_ALL': 'C.UTF-8'}, cwd=wd)
        except subprocess.TimeoutExpired:
            return False, 'délai dépassé'
        if p.returncode == 78:
            raise RuntimeError("Confinement seccomp indisponible")
        if p.returncode:
            return False, f'arrêt du processus ({p.returncode})'
        out.seek(0)
        try:
            result = parse_json(out.read(262144))
        except (ValueError, RecursionError):
            return False, 'sortie du processus invalide'
    if not isinstance(result, dict) or type(result.get('values')) is not list:
        return False, str(result.get('error', 'fonction absente'))[:80] if isinstance(result, dict) else 'invalide'
    answers = result['values']
    if 'error' in result or len(answers) != len(t['tests']):
        return False, f"test {len(answers)+1} / {str(result.get('error','absent'))[:80]}"
    for i, (actual, (_, expected)) in enumerate(zip(answers, t['tests']), 1):
        if not same(actual, expected):
            return False, f'test {i} incorrect'
    return True, f"{len(answers)} tests réussis"


@lru_cache(maxsize=1)
def vocabulary():
    return frozenset(DICTIONARY.read_text(encoding="utf8").casefold().splitlines())


def french(t, s):
    lines = s.splitlines()
    if len(lines) != len(t['lines']):
        return False, 'nombre de lignes'
    for i, (line, rule) in enumerate(zip(lines, t['lines']), 1):
        lo, hi, pattern, required = rule
        words = line.split()
        if not lo <= len(words) <= hi:
            return False, f'ligne {i}, {len(words)} mots'
        if not re.fullmatch(pattern, line):
            return False, f'ligne {i}, forme'
        for term in required:
            if not re.search(r'(?<!\w)' + re.escape(term) + r'(?!\w)', line, re.I):
                return False, f'ligne {i}, terme manquant « {term} »'
    for term in t.get('forbidden', []):
        if re.search(r'(?<!\w)' + re.escape(term) + r'(?!\w)', s, re.I):
            return False, f'terme interdit « {term} »'
    if t.get('unique') and len(set(s.casefold().split())) != len(s.split()):
        return False, 'mot répété'
    # Indicateur lexical indépendant du comptage des mots demandé dans la consigne.
    tokens = re.findall(r'[^\W\d_]+', s.casefold())
    if not tokens or 5*sum(token in vocabulary() for token in tokens) < 4*len(tokens):
        return False, 'couverture du lexique français inférieure à 80 %'
    return True, 'contraintes satisfaites'


def grade(t, text):
    s = unicodedata.normalize('NFC', text.strip())
    if not s:
        return False, 'réponse vide'
    cat = t['category']
    if cat == 'python':
        return check_code(t, text.strip())
    if cat == 'json':
        try:
            v = parse_json(text)
            if not conforms(v, t['schema']):
                return False, 'schéma incorrect'
            if not same(v, t['expected']):
                return False, 'valeur incorrecte'
        except (ValueError, RecursionError):
            return False, 'JSON invalide'
        return True, 'schéma et valeurs conformes'
    if cat == 'francais':
        return french(t, s)
    if cat in ('maths', 'long'):
        ok = s == t['expected']
        return ok, 'exact' if ok else 'réponse différente'
    raise ValueError(cat)
