#!/usr/bin/env python3
"""Exécution séquentielle, journal brut par identifiant, reprise atomique."""
import argparse
import datetime as dt
from decimal import Decimal
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.parse import urlsplit

import requests
from checks import ROOT, CATS, DICTIONARY, grade

RESULTS = ROOT / 'results'
COMMON = dict(temperature=0, seed=191226, max_tokens=int(os.environ.get('MAXTOK','4096')), stream=False)
REFERENCE = 'mistralai/mistral-5-nano'


def tag_name(s):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', s):
        raise argparse.ArgumentTypeError('tag invalide')
    return s


def dataset():
    raw = (ROOT / 'tasks.jsonl').read_bytes()
    tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = {t['id'] for t in tasks}
    if not tasks or len(ids) != len(tasks) or any(t['category'] not in CATS or
            not re.fullmatch('[A-Z][0-9]{2}',t['id']) for t in tasks):
        raise ValueError('Corpus invalide')
    return tasks, hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def grader_id():
    return hashlib.sha256(b''.join((ROOT/path).read_bytes() for path in
                                   ('checks.py','sandbox.py',DICTIONARY))).hexdigest()


def config(base, model, digest):
    base = base.rstrip('/')
    url = urlsplit(base)
    if (url.scheme not in ('http','https') or not url.hostname or url.username
            or url.password or url.query or url.fragment):
        raise ValueError('URL de base invalide ou contenant des identifiants')
    remote = url.hostname == 'openrouter.ai'
    if remote and url.scheme != 'https':
        raise ValueError('HTTPS obligatoire pour OpenRouter')
    if not url.path.rstrip('/'):
        base += '/api/v1' if remote else '/v1'
    options = dict(COMMON, model=model)
    if remote:
        options.update(reasoning={'effort':'minimal'},
                       provider={'only':['mistral'],'allow_fallbacks':False})
    else:
        options['thinking'] = False
    return dict(base_url=base, parameters=options, corpus_sha256=digest,
                backend='openrouter' if remote else 'ds4')


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',',':'), allow_nan=False)


def save(path, data):
    with tempfile.NamedTemporaryFile('w', encoding='utf8', dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def completion(session, cfg, task, secret):
    body = dict(cfg['parameters'], messages=[{'role':'user','content':task['prompt']}])
    endpoint = cfg['base_url']+'/chat/completions'
    headers = {'Authorization':'Bearer '+secret} if secret else {}
    for trial in range(1,5):
        start = time.monotonic()
        try:
            resp = session.post(endpoint, json=body, headers=headers,
                                timeout=(10,180), allow_redirects=False)
            elapsed = time.monotonic()-start
            if resp.status_code == 200:
                if secret and (secret.encode() in resp.content or secret in encode(resp.json())):
                    raise RuntimeError('Secret détecté dans le retour, sauvegarde refusée')
                data = resp.json()
                if not data.get('choices') or data.get('error') or data['choices'][0].get('error'):
                    raise RuntimeError('Réponse API en erreur, tâche non enregistrée')
                if cfg['backend']=='openrouter' and str(data.get('provider')).lower() != 'mistral':
                    raise RuntimeError('Fournisseur inattendu')
                return dict(id=task['id'], timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                            latency_s=round(elapsed,6), attempt=trial, raw=data)
            reason = f'HTTP {resp.status_code}'
            if resp.status_code not in (408, 429, 500, 502, 503, 504, 529):
                raise RuntimeError(reason)
        except requests.RequestException as e:
            reason = type(e).__name__
        if trial < 4:
            print(f"{task['id']} : {reason}, nouvelle tentative", file=sys.stderr, flush=True)
            time.sleep(2**trial)
    raise RuntimeError(f"Échec après quatre tentatives ({reason})")


def response_text(record):
    c = record['raw']['choices'][0]['message'].get('content')
    if c is None:
        return ''
    if not isinstance(c, str):
        raise ValueError('Format de contenu inattendu')
    return c


def record_hash(record):
    return hashlib.sha256(encode(record).encode('utf8')).hexdigest()


def score(task, record):
    if record['id'] != task['id']:
        raise ValueError('ID incohérent')
    raw = record['raw']
    choice = raw['choices'][0]
    message = choice['message']
    content = response_text(record)
    u = raw.get('usage') or {}
    reasoning = (u.get('completion_tokens_details') or {}).get('reasoning_tokens')
    visible = any(message.get(k) for k in ('reasoning','reasoning_content','reasoning_details')) or bool(
        re.search(r'<think>|\[THINK\]',content,re.I))
    passed, detail = grade(task, content)
    return dict(id=task['id'],category=task['category'],score=int(passed),detail=detail,
                latency_s=record['latency_s'],attempt=record['attempt'],
                prompt_tokens=u.get('prompt_tokens'),completion_tokens=u.get('completion_tokens'),
                reasoning_tokens=reasoning,reasoning_detected=bool(visible or reasoning),
                cost_usd=u.get('cost'),provider=raw.get('provider'),
                finish_reason=choice.get('finish_reason'),grader_sha256=grader_id(),
                raw_sha256=record_hash(record))


def run(folder, cfg, tasks, key, offline):
    manifest = folder/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != cfg:
            raise RuntimeError("Modèle, réglages ou corpus différents. Choisir un autre tag.")
    else:
        if offline or (folder/'raw').exists():
            raise RuntimeError('Manifeste absent')
        save(manifest, json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
    rawdir = folder/'raw'
    rawdir.mkdir(exist_ok=True)
    rows = []
    previous = {}
    scores = folder/'scores.jsonl'
    if not offline and scores.exists():
        previous = {r['id']:r for r in map(json.loads,scores.read_text().splitlines())}
    with requests.Session() as session:
        for t in tasks:
            path = rawdir/(t['id']+'.json')
            if path.exists():
                source = 'cache'
                record = json.loads(path.read_text())
            elif offline:
                raise RuntimeError(f"{t['id']} manque pour la reprise hors ligne")
            else:
                if cfg['backend']=='openrouter' and not key:
                    raise RuntimeError('Clé absente de la variable indiquée')
                source = 'API'
                record = completion(session, cfg, t, key)
                save(path, encode(record)+'\n')  # avant le vérificateur, même en cas d'interruption
            row = previous.get(t['id'])
            if (not row or row.get('grader_sha256') != grader_id()
                    or row.get('raw_sha256') != record_hash(record)):
                row = score(t, record)
            rows.append(row)
            if source == 'API':
                save(scores,''.join(encode(r)+'\n' for r in rows))
            print(f"{t['id']} {source} {row['score']} {row['detail']} | "
                  f"{row['latency_s']:.3f}s | {row['prompt_tokens']}+{row['completion_tokens']} "
                  f"raisonnement={row['reasoning_tokens']} détecté={row['reasoning_detected']} "
                  f"fin={row['finish_reason']}",flush=True)
    table = ''.join(encode(r)+'\n' for r in rows)
    if not scores.exists() or scores.read_text() != table:
        save(scores,table)
    for cat in (*CATS, 'total'):
        part = [r for r in rows if cat in ('total', r['category'])]
        print(f"{cat} {sum(r['score'] for r in part)}/{len(part)}")
    if all(r['cost_usd'] is not None for r in rows):
        print('USD',sum(Decimal(str(r['cost_usd'])) for r in rows))
    print("Réponses avec raisonnement détecté",sum(r['reasoning_detected'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url',required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--tag',required=True,type=tag_name)
    parser.add_argument('--api-key-env',metavar='VAR')
    parser.add_argument('--offline',action='store_true',help='Relire et recorriger sans accès API')
    args = parser.parse_args()
    os.umask(0o077)
    tasks,digest = dataset()
    cfg = config(args.base_url,args.model,digest)
    key = os.environ.get(args.api_key_env,'') if args.api_key_env else ''
    if args.api_key_env and not key and not args.offline:
        parser.error('variable de clé absente')
    if key and (key in encode(cfg) or key in args.tag):
        parser.error('secret interdit dans les paramètres')
    folder = RESULTS/args.tag
    if not args.offline:
        folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(folder,cfg,tasks,key,args.offline)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError) as err:
        sys.exit(f"Arrêt du banc ({type(err).__name__}) : {err}")
