#!/usr/bin/env python3
"""Compare des séries complètes, chaque autre tag par rapport au premier."""
import argparse
from decimal import Decimal
import json
from math import sqrt
import statistics
import sys

from run_tasks import RESULTS, COMMON, dataset, grader_id, record_hash, response_text, tag_name
from checks import CATS, LABELS


def wilson(good, n):
    z = 1.959963984540054
    p = good/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,center-half), min(1,center+half)


def load_run(tag, tasks, digest):
    folder = RESULTS / tag
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest['corpus_sha256'] != digest:
        raise ValueError(f'{tag} utilise un autre corpus')
    if any(manifest['parameters'].get(k) != v for k,v in COMMON.items()):
        raise ValueError(f'{tag} a des paramètres différents')
    rows = [json.loads(line) for line in (folder/'scores.jsonl').read_text().splitlines()]
    result = {r['id']:r for r in rows}
    if len(result) != len(rows) or set(result) != {t['id'] for t in tasks}:
        raise ValueError(f'{tag} est incomplet ou comporte des doublons')
    version = grader_id()
    for task in tasks:
        row = result[task['id']]
        if row['grader_sha256'] != version or row['category'] != task['category'] or row['score'] not in (0,1):
            raise ValueError(f'{tag} a des scores incompatibles. Recalculer hors ligne.')
        raw = json.loads((folder/'raw'/(row['id']+'.json')).read_text())
        if raw['id'] != row['id'] or row['raw_sha256'] != record_hash(raw):
            raise ValueError(f"{tag} réponse mal identifiée")
        row['text'] = response_text(raw).strip()
    return result


def groups(tasks):
    for cat,label in zip(CATS,LABELS):
        yield label,[t['id'] for t in tasks if t['category']==cat]
    yield 'Global',[t['id'] for t in tasks]


def rate(rows,ids):
    n = len(ids)
    good = sum(rows[k]['score'] for k in ids)
    lo,hi = wilson(good,n)
    return f'{good}/{n} · {good/n:.1%} [{lo:.1%}, {hi:.1%}]'


def paired(base, candidate, ids):
    wins,losses = [],[]
    equal_text = 0
    for k in ids:
        x,y = base[k],candidate[k]
        if x['score'] < y['score']:
            wins.append(k)
        if x['score'] > y['score']:
            losses.append(k)
        equal_text += x['text'] == y['text']
    return wins,losses,len(ids)-len(wins)-len(losses),equal_text


def summary(tag, rows, tasks):
    print(f'## {tag}\n')
    print('| Catégorie | Réussite et IC à 95 % |')
    print('|---|---:|')
    for label,ids in groups(tasks):
        print(f'| {label} | {rate(rows,ids)} |')
    items = list(rows.values())
    print(f"\nLatence médiane de {statistics.median(r['latency_s'] for r in items):.3f} s. "
          f"Raisonnement détecté sur {sum(r['reasoning_detected'] for r in items)}/{len(items)} réponses.")
    if all(r.get('cost_usd') is not None for r in items):
        print(f"Coût déclaré de {sum(Decimal(str(r['cost_usd'])) for r in items)} USD.")
    failed = [f"{r['id']} ({r['detail']})" for r in items if not r['score']]
    print('\n'+('Échecs — '+', '.join(failed) if failed else 'Aucun échec.')+'\n')


def comparison(a,b,base,candidate,tasks):
    print(f'## {b} par rapport à {a}\n')
    print(f'| Catégorie | {a} | {b} | Écart en points | Gains | Pertes | Accord des verdicts | Textes identiques |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for label,ids in groups(tasks):
        wins,losses,equal,identical = paired(base,candidate,ids)
        n = len(ids)
        print(f'| {label} | {rate(base,ids)} | {rate(candidate,ids)} | '
              f'{100*(len(wins)-len(losses))/n:+.1f} | {len(wins)} | {len(losses)} | '
              f'{equal}/{n} ({equal/n:.1%}) | {identical}/{n} |')
    print('\n### Régressions\n')
    if not losses:
        print('Aucune.')
    for k in losses:
        print(f"- {k} — {candidate[k]['detail']}")
    print('\n### Gains\n')
    print(', '.join(wins) if wins else 'Aucun.')
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags',type=tag_name,nargs='+')
    args = parser.parse_args()
    tasks,digest = dataset()
    data = {tag:load_run(tag,tasks,digest) for tag in args.tags}
    ref = args.tags[0]
    for tag,rows in data.items():
        summary(tag,rows,tasks)
    for tag in args.tags[1:]:
        comparison(ref,tag,data[ref],data[tag],tasks)
    print("Les intervalles de Wilson à 95 % concernent les taux de réussite. "
          "Le premier tag fait référence. Un gain est un passage de 0 à 1, une perte de 1 à 0. "
          "L’accord inclut les échecs communs. Les textes sont comparés après retrait des blancs extérieurs.")


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f'Comparaison impossible — {exc}')
