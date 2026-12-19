"""Oracles et jeux d'entrées originaux. Seuls les énoncés partent au modèle."""
import inspect
import random


def catalogue(noms):
    d = {}
    for nom in noms:
        mot = ' '.join(nom.split())
        if mot:
            d.setdefault(mot.casefold(), mot)
    return list(d.values())


def rideau(heures):
    minutes = sorted({int(x[:2])*60 + int(x[3:]) for x in heures})
    if not minutes:
        return None
    return max(b-a for a, b in zip(minutes, minutes[1:]+[minutes[0]+1440]))


def cagnotte(total, parts):
    den = sum(parts)
    base = [total*x//den for x in parts]
    for i in sorted(range(len(parts)), key=lambda i: -(parts[i]*total % den))[:total-sum(base)]:
        base[i] += 1
    return base


def signaler(valeurs, seuil, duree):
    n = 0
    out = []
    for i, x in enumerate(valeurs):
        n = n+1 if x is not None and x >= seuil else 0
        if n == duree:
            out.append(i+1-n)
    return out


def guichet(actions):
    vus, file = set(), []
    for op, ident in actions:
        if op == 'arrive':
            if ident not in vus:
                file.append(ident)
                vus.add(ident)
        elif ident in vus:
            vus.remove(ident)
            file.remove(ident)
    return file


def lots(poids, limite):
    out = []
    for p in poids:
        if not out or sum(out[-1])+p > limite:
            out.append([])
        out[-1].append(p)
    return out


def balises(texte):
    out = []
    segment = ''
    fuite = False
    for ch in texte:
        if fuite:
            segment += ch
            fuite = False
        elif ch == '\\':
            fuite = True
        elif ch == '|':
            out.append(segment)
            segment = ''
        else:
            segment += ch
    return out + [segment + '\\'*fuite]


def affluence(creneaux):
    if not creneaux:
        return [0, None]
    instants = sorted(set(a for a, _ in creneaux))
    n, t = max((sum(a <= x < b for a,b in creneaux), -x) for x in instants)
    return [n, -t]


def facturer(releves, module):
    return sum((b-a) % module for a,b in zip(releves, releves[1:])
               if a is not None and b is not None)


def relances(historique, date):
    dernier = {}
    for jour, code, delai in historique:
        if jour <= date and jour >= dernier.get(code, (-1,))[0]:
            dernier[code] = jour, delai
    return sorted(c for c, (j, d) in dernier.items() if d is not None and j+d <= date)


def ateliers(dependances):
    reste = set(dependances)
    vagues = []
    while reste:
        valides = sorted(k for k in reste if reste.isdisjoint(dependances[k]))
        if not valides:
            return None
        reste.difference_update(valides)
        vagues.append(valides)
    return vagues


def devis(options, besoin):
    if besoin == 0:
        return 0
    if not options:
        return None
    dp = [0]
    for x in range(1, besoin+1):
        dp.append(min(c+dp[max(0, x-t)] for t,c in options))
    return dp[-1]


def passation(traces):
    etat = {}
    for cle, valeur in traces:
        for k in list(etat):
            if k == cle or k.startswith(cle + '/'):
                del etat[k]
        if valeur is not None:
            etat[cle] = valeur
    return etat


def ruban(donnees, quota):
    candidats = [(j-i, -i) for i in range(len(donnees)) for j in range(i+1, len(donnees)+1)
                  if len(set(donnees[i:j])) <= quota]
    taille, debut = max(candidats, default=(0, 0))
    return [-debut, taille]


def pointage(entrees, sorties, tolerance):
    disponibles = sorted(entrees)
    total = 0
    for s in sorted(sorties):
        choix = next((e for e in disponibles if s-tolerance <= e <= s), None)
        if choix is not None:
            total += 1
            disponibles.remove(choix)
    return total


def douane(routes, depart, arrivee, plafond):
    couts = {depart: 0}
    for _ in range(plafond):
        old = couts.copy()
        for u,v,c in routes:
            if u in old:
                couts[v] = min(couts.get(v, float('inf')), old[u]+c)
    return couts.get(arrivee)


def comptoir(operations):
    piles = [[]]
    for op, n in operations:
        if op == 'ouvre':
            piles.append([])
        elif op == 'annule':
            piles.pop()
        elif op == 'valide':
            items = piles.pop()
            piles[-1].extend(items)
        else:
            piles[-1].append(n)
    return sum(piles[0])


def jauge(prises, fin, plancher):
    niveau = {}
    for minute, valeur in prises:
        niveau[minute] = valeur
    dernier, duree = None, 0
    for t in range(fin):
        dernier = niveau.get(t, dernier)
        duree += int(dernier is not None and dernier < plancher)
    return duree


def livrets(plages):
    import itertools
    best = (0, 0)
    for n in range(1, len(plages)+1):
        for subset in itertools.combinations(sorted(plages), n):
            if all(a[1] <= b[0] for a,b in zip(subset, subset[1:])):
                best = max(best, (sum(v for _,_,v in subset), -n))
    return [best[0], -best[1]]


def vitrines(grille):
    cells = {(i,j) for i,row in enumerate(grille) for j,ch in enumerate(row) if ch == '#'}
    out = []
    while cells:
        stack = [cells.pop()]
        taille = bord = 0
        while stack:
            i,j = stack.pop()
            taille += 1
            for y,x in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                if not (0 <= y < len(grille) and 0 <= x < len(grille[y]) and grille[y][x] == '#'):
                    bord += 1
                elif (y,x) in cells:
                    stack.append((y,x))
                    cells.remove((y,x))
        out.append([taille, bord])
    return sorted(out, key=lambda a: (-a[0], a[1]))


def code_tasks():
    out = []
    rng = random.Random(97164)
    def add(f, desc, cases):
        signature = f.__name__ + str(inspect.signature(f))
        prompt = (
            f"Écris la fonction Python 3.11 {signature}. {desc} "
            "Renvoie la valeur, sans affichage. Réponds uniquement par le code autonome, "
            "sans exemple ni accès externe. Modules disponibles si nécessaire : collections, "
            "itertools, math, functools, operator, bisect, heapq, re, string, statistics, "
            "typing, datetime, calendar, unicodedata, decimal, fractions, copy, json. "
            "Les positions commencent à 0. Les entiers doivent rester des entiers.")
        out.append((dict(id=f'P{len(out)+1:02}', category='python', prompt=prompt,
                         function=f.__name__, tests=[[list(a), f(*a)] for a in cases]),
                    inspect.getsource(f)))
    def single(*xs):
        return [(x,) for x in xs]

    add(catalogue, "Nettoie une liste de noms de présentoirs. Réduis toute suite d'espaces blancs à un espace, retire les blancs aux extrémités, omets les résultats vides. Déduplique après nettoyage selon str.casefold(), en conservant la première graphie nettoyée et l'ordre de première rencontre. Renvoie la liste.",
        single([], [' ','\t'], ['A','b','a','B'], [' Rue   Neuve ','rue\tneuve','X'], ['ß','SS','ss'], ['Île','Ile','ÎLE'], ['\nT\nh\t','T h','  '], ['Léo','LÉO','leO']))
    add(rideau, "Les levées quotidiennes d'un rideau sont données en chaînes HH:MM (horloge 24 h). Renvoie le plus grand écart en minutes entre deux levées successives, y compris vers le lendemain. Ignore les doublons. Une seule heure distincte donne 1440, aucune donne None.",
        single([], ['00:00'], ['07:02']*2, ['23:55','00:05'], ['12:00','00:00','06:59'], ['03:23','18:17','12:51','03:23'], ['00:00','08:00','16:00'], ['12:12','12:11','12:13']))
    add(cagnotte, "Répartis un total entier de centimes >= 0 entre des poids entiers >= 0 de somme positive. Attribue d'abord les planchers des parts proportionnelles exactes. Distribue le solde, un centime par bénéficiaire, par reste fractionnaire décroissant puis indice croissant. Renvoie la liste dans l'ordre initial. Pas de perte de précision pour les grands totaux.",
        [(0,[1]),(3,[0,2,2]),(11,[1,1,1]),(19,[5,1,3]),(2,[1,4,0,2]),(10**18+7,[2,1,4]),(9,[7]),(22,[1,3,7,0])])
    add(signaler, "Dans une liste de mesures entières ou None, renvoie en ordre croissant les indices de début des séquences maximales de mesures consécutives >= seuil dont la longueur atteint ou dépasse duree (entier >= 1). Une lacune None casse la séquence. Un seul indice par séquence.",
        [([],1,1),([4],4,1),([2,4,4,4,None,4,8],4,2),([None,None],0,1),([3,3,3],0,4),([-2,-1,-5,-1],-2,1),([0,0,None,0,0],0,2),([4,4,3,4],4,2)])
    add(guichet, "Reconstitue la file à partir de paires [opération, nom]. 'arrive' place le nom en fin de file sauf s'il y figure déjà. 'part' le retire s'il y figure. Un retour ultérieur est permis. Renvoie la liste finale des noms.",
        single([], [['part','A']], [['arrive','A']]*3, [['arrive','B'],['arrive','A'],['arrive','B']], [['arrive','Z'],['part','Z']], [['arrive','b'],['arrive','a'],['part','b'],['arrive','b']])+
        single(*[[[rng.choice(['part','arrive']),rng.choice('abcd')] for _ in range(30)] for _ in range(6)]))
    add(lots, "Emballe dans l'ordre ces poids entiers positifs, tous <= limite. Chaque lot reçoit le plus long préfixe restant dont la somme ne dépasse pas limite. Renvoie la liste des lots, chacun étant la liste de ses poids.",
        [([],5),([5],5),([3,1,1,1],5),([2,2,2],3),([1,1,1],10),([6,1,3,4,5],7)]+[([rng.randint(1,15) for _ in range(25)],15) for _ in range(5)])
    add(balises, r"Décode une ligne de champs séparés par |. Une barre oblique inverse (\) neutralise le caractère suivant, quel qu'il soit, et disparaît. Si elle est seule en fin de texte, conserve-la. Garde tous les champs vides. Renvoie la liste des chaînes décodées, une chaîne vide constitue un champ vide.",
        single('', '|', '||x|', r'A\|B|C', r'a\\|b', 'x\\', r'\Q\\\|b', '||\\', r'\\\||\\', 'café| thé '))
    add(affluence, "Chaque visite est un intervalle entier [début, fin[ non vide. À partir de ces paires non triées, renvoie [effectif maximal simultané, premier instant où il est atteint]. Une liste vide donne [0, None].",
        single([], [[1,2]], [[3,5],[1,3]], [[-8,-2],[-3,0]], [[0,1],[4,6],[1,6],[0,2]], [[2,6]]*4, [[0,10**9],[1,3],[2,4]])+
        single(*[[[a,a+rng.randint(1,8)] for a in rng.choices(range(-5,12), k=15)] for _ in range(5)]))
    add(facturer, "Un compteur cyclique va de 0 à module-1. Renvoie la somme des consommations entre lectures adjacentes toutes deux connues. Une lecture None interdit de franchir la lacune. Entre deux lectures adjacentes connues la consommation est un entier dans [0, module[. Le module est positif.",
        [([],10),([None],1),([3,3],7),([8,2,0],10),([None,3,1,None,4,1],5),([0,None,9],10),([0,0],1),([7,0,7,0],8)])
    add(relances, "Chaque fiche [jour, code, délai] remplace entièrement la précédente du même code. Jours entiers >= 0, codes chaînes, délai entier >= 0 ou None pour clôturer. À la date demandée, ne considère que les fiches de jour <= date. Pour chaque code retiens le jour maximal, puis la dernière occurrence dans la liste en cas d'égalité. Renvoie les codes ouverts dont jour + délai <= date, triés lexicographiquement.",
        [([],0),([[0,'c',0]],0),([[1,'b',0],[2,'b',None]],3),([[0,'a',1],[0,'a',None],[0,'b',0]],1),([[9,'z',1],[0,'z',9],[5,'y',0]],9),([[3,'a',None],[1,'a',0]],5)]+
        [([[rng.randrange(10),rng.choice('acbd'),rng.choice([0,1,2,None])] for _ in range(20)],7) for _ in range(6)])
    add(ateliers, "Le dictionnaire associe à chaque atelier (chaîne) la liste de ses prérequis, tous présents comme clés. Planifie des vagues successives contenant chacune tous les ateliers encore à faire dont les prérequis sont achevés avant cette vague. Renvoie la liste des vagues, chacune triée lexicographiquement, ou None si tout achever est impossible.",
        single({}, {'a':[]}, {'b':['a'],'a':[],'c':[],'d':['b','c']}, {'a':['a']}, {'x':[],'p':['q'],'q':['p']}, {'k':['t','t'],'t':[]}, {'a':['b'],'b':['c'],'c':[],'e':['c'],'d':['a','e']}))
    add(devis, "Les options sont des paires [capacité, prix], deux entiers strictement positifs. Chaque option est achetable autant de fois que voulu. Renvoie le prix minimal pour obtenir au moins besoin unités, même en cas d'excédent. Besoin entier de 0 à 300. Si impossible, renvoie None.",
        [([],0),([],2),([[7,2]],8),([[3,4],[4,5]],6),([[2,8],[9,9]],3),([[1,1],[1,2]],0),([[5,7],[10,15],[3,4]],300)]+
        [([[rng.randint(1,20),rng.randint(1,20)] for _ in range(5)],rng.randint(2,70)) for _ in range(6)])
    add(passation, "Applique dans l'ordre des écritures [chemin, valeur] à un dictionnaire plat vide. Chaque écriture supprime l'ancienne valeur du chemin ET tous ses descendants, puis stocke la nouvelle valeur au chemin sauf si elle vaut None. Les segments non vides sont séparés par /. Une écriture n'efface jamais un ancêtre. Renvoie le dictionnaire plat final.",
        single([], [['a',None]], [['a',0],['a/b','']], [['a',5],['a/b',1],['ab',2],['a',None]], [['x/y/z',1],['x/y',3]], [['p/q',1],['p/qq',2],['p/q',None]], [['a/b',False],['a',0],['a/c',1],['a/c/d',None]], [['a',1],['a/b',3],['a/b',None]]))
    add(ruban, "Un ruban contient une liste de codes entiers. Cherche le plus long segment contigu avec au plus quota codes distincts (quota entier >= 0). En cas d'égalité, privilégie le début le plus à gauche. Renvoie [indice de début, longueur] ou [0, 0] si aucun segment non vide ne convient.",
        [([],2),([2,2],0),([4],1),([1,1,2,2],1),([0,2,3,2,3],2),([1,2,3],5)]+
        [(rng.choices(range(5), k=28),q) for q in range(1,5) for _ in range(3)])
    add(pointage, "Les deux listes non triées contiennent des minutes entières, doublons possibles. Associe un maximum d'entrées à des sorties, chaque occurrence étant utilisable au plus une fois. Une paire (e,s) est admise si 0 <= s-e <= tolerance. Renvoie le nombre maximal de paires.",
        [([],[],0),([1],[],2),([],[1],2),([0,1],[1,2],1),([2,2,1],[2,2],0),([7,3],[2,1],10),([2,5],[6,2],1)]+
        [(rng.choices(range(14),k=10),rng.choices(range(11),k=9),q) for q in range(7)])
    add(douane, "Les routes sont des triplets [origine, destination, taxe entière positive ou nulle]. Les villes sont des chaînes. Chaque route est orientée. Renvoie la taxe totale minimale pour aller de depart à arrivee en au plus plafond routes (0 à 30), ou None si impossible. Rester sur place coûte zéro.",
        [([], 'a','a',0),([], 'a','b',3),([['a','b',1]],'a','b',0),([['a','b',1]],'b','a',1),([['a','b',2],['b','c',1],['a','c',8]],'a','c',1),([['a','b',3],['a','b',0]],'a','b',1)]+
        [([[rng.choice('abcd'),rng.choice('abcd'),rng.randrange(10)] for _ in range(12)],'a','d',i) for i in range(1,9)])
    add(comptoir, "Un journal est une suite [op, n]. 'ajout' crédite l'entier signé n. 'ouvre' commence une transaction imbriquable. 'annule' supprime tout le contenu de la dernière transaction ouverte et la ferme. 'valide' ferme cette transaction en intégrant son contenu au niveau parent. Ignore n hors ajout. Les fermetures sont valides. À la fin, annule toutes les transactions encore ouvertes. Renvoie le solde en partant de zéro.",
        [([[ch, n] if isinstance(ch,str) else ['ajout',ch] for n,ch in enumerate(seq)],) for seq in
         [[], [3,-4], ['ouvre',2], ['ouvre',5,'valide'], [1,'ouvre',3,'annule',-1], ['ouvre',2,'ouvre',4,'valide','annule'], [1,'ouvre',2,'ouvre',3,'valide'], [2,'ouvre',8,'ouvre',10,'annule','valide',-1], ['ouvre',-2,'valide','ouvre',10]]])
    add(jauge, "Les prises [minute, niveau] sont non triées. Une mesure remplace la précédente à partir de sa minute incluse jusqu'à la suivante. En cas d'égalité de minute, la dernière entrée de la liste l'emporte. Le niveau None signifie inconnu. Renvoie le nombre de minutes connues strictement sous le plancher dans [0, fin[. Avant la première mesure le niveau est inconnu. Minutes entières >= 0, fin entre 0 et 10000.",
        [([],3,0),([[2,0]],0,1),([[1,2],[5,None],[7,1]],9,3),([[4,1],[1,2],[1,4],[10,0]],7,4),([[0,-1],[0,0]],1,0),([[1,5],[1,1]],6,2)]+
        [([[rng.randrange(30),rng.choice([0,1,2,None,3])] for _ in range(18)],21,2) for _ in range(7)])
    add(livrets, "Choisis des créneaux compatibles pour imprimer des livrets. Chaque triplet [début, fin, gain] a des valeurs entières et début < fin. Deux créneaux peuvent se toucher mais sans se chevaucher. Un créneau ne sert qu'une fois. Maximise le gain total, puis minimise à gain égal le nombre de créneaux. Renvoie [gain, nombre]. Le choix vide est possible. Au plus 12 créneaux.",
        single([], [[0,2,-1]], [[0,3,4],[3,5,4],[0,5,8]], [[1,2,2],[1,2,2],[2,3,0]], [[0,9,15],[1,4,8],[4,6,9],[6,9,1]])+
        single(*[[[a,a+rng.randint(1,7),rng.randint(-2,9)] for a in rng.choices(range(16),k=10)] for _ in range(7)]))
    add(vitrines, "Une grille rectangulaire de chaînes contient des cases vitrées (symbole #) et des cases vides (symbole point). Regroupe les cases vitrées reliées par un côté. Pour chaque groupe, calcule [nombre de cases, périmètre] en comptant chaque côté donnant sur le vide ou l'extérieur, trous compris. Renvoie ces paires par taille décroissante puis périmètre croissant, doublons inclus. La grille peut être vide.",
        single([], ['...'], ['#'], ['#.', '.#'], ['###','#.#','###'], ['##.####','##.....'], ['##..','..##'], ['.#.#','####','#.#.'])+
        single(*[[''.join(rng.choices('#.',k=9)) for _ in range(6)] for _ in range(5)]))
    return out
