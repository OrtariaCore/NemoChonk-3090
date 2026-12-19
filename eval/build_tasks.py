"""Construit le corpus. Tout le hasard est local et déterministe."""
from collections import Counter
import datetime as dt
from fractions import Fraction
import itertools as it
import json
import random

from checks import ROOT, CATS, grade
from exercices import code_tasks


def maths():
    out = []
    def add(q, ans, fmt="un entier en base dix, sans unité"):
        out.append(dict(id=f'M{len(out)+1:02}', category='maths',
                        prompt=q + " Réponds uniquement par " + fmt + ".", expected=str(ans)))
    add("Une libraire déballe 17 cartons de 24 carnets. Elle en réserve 39 et écarte 14 autres carnets abîmés. Elle forme autant de lots de 7 que possible avec le reste. Combien de carnets utilisables et non réservés restent hors lot ?", (17*24-39-14)%7)
    add("Une navette part à 22:47, roule 2 h 36, s'arrête 28 minutes puis roule encore 1 h 54. Quelle est son heure d'arrivée sur une horloge de 24 heures, sans changement de fuseau ni d'heure légale ?",(dt.datetime(2025,1,1,22,47)+dt.timedelta(hours=3,minutes=36+28+54)).strftime('%H:%M'),"l'heure au format HH:MM (deux chiffres par champ)")
    add("Au labo, 540 mL de teinture contiennent 35 % de pigment en volume. On retire 120 mL du mélange homogène puis on ajoute 80 mL de pigment pur. Les volumes s'additionnent. Quelle fraction du volume final est du pigment ?", Fraction(420*35//100+80,500), "une fraction irréductible au format a/b")
    add("Un atelier fabrique exactement 41 objets, bols à 3 poignées et vases à 5 poignées, pour un total de 173 poignées. Combien de bols ?", next(x for x in range(42) if x*3+5*(41-x)==173))
    add("Un capteur envoie sa première trame à la minute 7 puis toutes les 18 minutes. Un autre démarre à la minute 13 puis toutes les 24 minutes. À quelle première minute strictement après la minute 200 envoient-ils ensemble ?",next(t for t in range(201,500) if (t-7)%18==(t-13)%24==0))
    add("Un coffre contient 6 plaquettes rouges, 5 vertes et 3 bleues. On pioche uniformément 3 plaquettes sans remise. Quelle est la probabilité d'avoir exactement deux couleurs différentes ?", (lambda xs: Fraction(sum(len(set(x))==2 for x in xs),len(xs)))(list(it.combinations('R'*6+'V'*5+'B'*3,3))),"une fraction irréductible au format a/b")
    add("Les visites A, B, C, D et E ont chacune lieu une fois, sur cinq jours successifs à raison d'une par jour. C est juste après A. E précède B. D n'est ni en premier ni en dernier. A précède E. Donne toutes les suites possibles, dans l'ordre lexicographique.", ','.join(''.join(p) for p in it.permutations('ABCDE') if p.index('C')==p.index('A')+1 and p.index('A')<p.index('E')<p.index('B') and p[0]!='D' and p[-1]!='D'), "les suites de cinq lettres majuscules, séparées par une virgule sans espaces")
    add("Pour un ferry on vend des billets adultes à 17 € et jeunes à 11 €. Seuls les adultes paient en plus 2 € de réservation chacun. La caisse reçoit exactement 700 €, sans autre recette. Sur les répartitions possibles en nombres entiers positifs ou nuls, quel est le nombre maximal de passagers ?",max(a+b for a in range(40) for b in range(65) if 19*a+11*b==700))
    add("Un plan quadrillé mène de (0,0) à (7,5) par pas (1,0) ou (0,1). Les deux carrefours (2,2) et (5,3) sont interdits. Combien de chemins restent possibles ?",sum(all((sum(i<k for i in xs),k-sum(i<k for i in xs)) not in [(2,2),(5,3)] for k in (4,8)) for xs in it.combinations(range(12),7)))
    add("L'horodateur retarde de 7 minutes par 6 heures réelles à vitesse constante. On le règle mercredi à 08:00 exactement. Quand il indique vendredi 07:04 pour la première fois après ce réglage, combien de minutes réelles se sont écoulées ? Aucun changement d'heure.",(48*60-56)*360//353)
    add("Au cours de 10 jours consécutifs, un kiosque ouvre exactement 6 jours. Il est fermé le quatrième jour et ne peut pas rester fermé deux jours de suite. Combien de calendriers distincts sont possibles ?",sum(3 in s and all(y-x>1 for x,y in zip(s,s[1:])) for s in it.combinations(range(10),4)))
    add("Un outil arrondit chaque mesure à l'entier le plus proche, une demie exactement vers le haut. Parmi les nombres entiers de pièces n de 1 à 190, combien donnent 37 quand l'outil arrondit 100 × n / 190 ?",sum(365*190<=1000*n<375*190 for n in range(1,191)))
    add("Un aquarium est rempli aux 3/8. Ajouter 21 litres le remplit aux 2/3. Après cet ajout, on vide exactement 25 % de l'eau présente. Combien de litres manque-t-il alors pour remplir complètement le bac ?",int(21/(Fraction(2,3)-Fraction(3,8))*(1-Fraction(2,3)*Fraction(3,4))))
    add("Quatre ateliers A, B, C, D produisent respectivement 8, 11, 6, 9 caisses par jour travaillé. Il faut exactement 97 caisses sur 11 journées de travail en tout (une seule affectation par journée). Chaque atelier doit travailler au moins une journée. Combien de quadruplets de nombres de journées (A,B,C,D) conviennent ? Ignore l'ordre dans le calendrier.",sum(sum(x)==11 and sum(a*b for a,b in zip(x,[8,11,6,9]))==97 for x in it.product(range(1,9),repeat=4)))
    add("Une signalétique emploie trois encres A, B et C sur un anneau de 8 cases numérotées. Deux cases voisines, y compris 8 et 1, doivent différer. Combien d'affectations emploient exactement trois A et au moins un B et un C ? Des rotations différentes sur les cases numérotées comptent séparément.",sum(s.count('A')==3 and len(set(s))==3 and all(s[i]!=s[i-1] for i in range(8)) for s in it.product('ABC',repeat=8)))
    return out


def francais():
    out = []
    def add(q, rules, example, forbidden=(), unique=False):
        prompt = ("Rédige en français. Aucune introduction ni mise en forme supplémentaire. "
                  "Compte les mots en séparant sur les blancs, ponctuation attachée incluse. "
                  "Les termes imposés ou interdits sont des mots entiers, sans distinction de casse "
                  "sauf pour les débuts, fins ou graphies explicitement fixés. " + q)
        task = dict(id=f'F{len(out)+1:02}',category='francais',prompt=prompt,lines=rules,
                    forbidden=list(forbidden),unique=unique)
        assert grade(task,example)[0], (task['id'],grade(task,example))
        out.append(task)

    add("Annonce la fermeture du musée sur une seule ligne de 9 à 12 mots. Commence exactement par « Le musée », inclus les mots « sera », « fermé » et « mardi », termine par un point. N'emploie ni « demain » ni « travaux ».",
        [[9,12,r'Le musée\s.+\.', ['sera','fermé','mardi']]], "Le musée sera fermé mardi pour la révision des alarmes.", ['demain','travaux'])
    add("Prépare deux lignes pour un avis de collecte, de 5 à 8 mots chacune. La première commence par « Déposez » et contient « les » et « piles ». La seconde commence par « Gardez » et contient « votre » et « reçu ». Termine chaque ligne par un point. Aucun chiffre.",
        [[5,8,r'Déposez\s[^\d]+\.', ['les','piles']], [5,8,r'Gardez\s[^\d]+\.', ['votre','reçu']]],
        "Déposez les piles dans le bac.\nGardez votre reçu de dépôt.")
    add("Transforme « Le colis est arrivé » en question sur une ligne de 6 à 9 mots, commençant exactement par « Est-ce que le colis » et finissant par « ? ». Conserve « est » et « arrivé ». Un seul point d'interrogation.",
        [[6,9,r'Est-ce que le colis\s[^?]+\?', ['est','arrivé']]], "Est-ce que le colis est arrivé ?")
    add("Écris un titre de 7 mots pour une randonnée nocturne. Une ligne en lettres minuscules uniquement, mots séparés par un espace simple, sans ponctuation ni mot répété. Fais figurer « sous », « la », « lune » et « sentier ».",
        [[7,7,r'[a-zàâäçéèêëîïôöùûüÿœæ]+(?: [a-zàâäçéèêëîïôöùûüÿœæ]+){6}', ['sous','la','lune','sentier']]],
        "sur un sentier sous la lune rousse",unique=True)
    add("Rédige un rappel courtois en trois lignes. Ligne 1 exactement « Bonjour, ». Ligne 2 de 8 à 11 mots, commençant par « Merci de » et se terminant par un point, avec « confirmer », « votre » et « présence ». Ligne 3 exactement « Bien cordialement, ». N'utilise ni « tu » ni « ton ».",
        [[1,1,r'Bonjour,',[]],[8,11,r'Merci de\s.+\.',['confirmer','votre','présence']],[2,2,r'Bien cordialement,',[]]],
        "Bonjour,\nMerci de confirmer votre présence avant jeudi prochain.\nBien cordialement,", ['tu','ton'])
    add("Pour annoncer la fin de la pluie, fais un acrostiche de trois lignes dont les initiales sont S, O, L en majuscules dans cet ordre. Chaque ligne compte 4 à 6 mots et finit par un point. Impose « la » et « pluie » à la première, « le » et « ciel » à la deuxième, « les » et « oiseaux » à la troisième.",
        [[4,6,r'S.+\.', ['la','pluie']],[4,6,r'O.+\.', ['le','ciel']],[4,6,r'L.+\.', ['les','oiseaux']]],
        "Soudain la pluie cesse.\nOn voit le ciel bleu.\nLes oiseaux chantent enfin.")
    add("Reformule une indisponibilité sans négation explicite. Une seule ligne de 10 mots commençant par « Nous sommes » et se terminant par « dès lundi. ». Inclure « disponibles ». Mots interdits : « ne », « pas », « jamais », « plus ».",
        [[10,10,r'Nous sommes\s.+\sdès lundi\.', ['disponibles']]],
        "Nous sommes disponibles pour vous recevoir sur place dès lundi.",['ne','pas','jamais','plus'])
    add("Donne deux consignes pour une bibliothèque. Deux lignes de 6 à 9 mots chacune, numérotation comprise. Commence respectivement par « 1. Veuillez » et « 2. Veuillez ». Termine chaque ligne par un point. Inclus « les », « livres », « ranger » sur la première, « votre », « voix », « baisser » sur la seconde. Aucune virgule.",
        [[6,9,r'1\. Veuillez\s[^,]+\.', ['les','livres','ranger']],[6,9,r'2\. Veuillez\s[^,]+\.', ['votre','voix','baisser']]],
        "1. Veuillez ranger les livres après lecture.\n2. Veuillez baisser votre voix dans la salle.")
    add("Écris sur une seule ligne un avis de retard de 11 à 14 mots pour des voyageurs. Il doit commencer par « Votre train », contenir « aura », « minutes » et « retard », et se terminer par un point. Écris le nombre quinze en lettres, aucun chiffre.",
        [[11,14,r'Votre train\s[^\d]+\.', ['aura','minutes','retard','quinze']]],
        "Votre train aura quinze minutes de retard à son arrivée en gare.")
    add("Écris une invitation au jardin sur deux lignes. La première compte exactement 6 mots, commence par « Venez » et finit par « notre jardin. ». La seconde compte exactement 7 mots, commence par « Nous » et finit par « avec vous. ». Interdis « demain » et « aujourd’hui » (les deux formes d'apostrophe).",
        [[6,6,r'Venez\s.+\snotre jardin\.',[]],[7,7,r'Nous\s.+\savec vous\.',[]]],
        "Venez donc visiter aussi notre jardin.\nNous partagerons nos belles récoltes avec vous.",['demain','aujourd’hui',"aujourd'hui"])
    return out


def structured():
    out = []
    def schema(spec):
        if isinstance(spec, dict):
            return {'type':'object', 'properties':{k:schema(v) for k,v in spec.items()},
                    'required':list(spec),'additionalProperties':False}
        if isinstance(spec, list):
            return {'type':'array','items':schema(spec[0])}
        return {'type':spec.split('|') if '|' in spec else spec}
    def add(source, rule, spec, answer):
        sch = schema(spec)
        prompt = ("Réponds uniquement par un objet JSON valide sans balises, sans clés supplémentaires ni doublons. "
                  "Respecte la casse des valeurs. Écris les entiers sans partie décimale. "
                  +rule+"\nSource : "+source+"\nSchéma JSON : "+json.dumps(sch, ensure_ascii=False, separators=(',',':')))
        assert grade(dict(category='json',schema=sch,expected=answer),json.dumps(answer))[0]
        out.append(dict(id=f'J{len(out)+1:02}',category='json',prompt=prompt,schema=sch,expected=answer))
    s,i,b='string','integer','boolean'
    add("Reçu AR-071 | 3 courroies à 7,35 € pièce | 2 vis à 0,08 € pièce | port 3 € | remise globale 1,20 €. Pas d'autre taxe.",
        "Extrais la référence complète, le nombre d'articles physiques hors port et le total net en centimes, port compris.",
        {'ref':s,'articles':i,'net_centimes':i},{'ref':'AR-071','articles':5,'net_centimes':2401})
    add("Atelier cyan, séance du 03/04/2027 à 09:05, durée 85 min, salle 06B. Rectificatif : la séance est décalée de 35 minutes le même jour. Salle inchangée.",
        "Le texte utilise JJ/MM/AAAA. Donne la date ISO AAAA-MM-JJ, la salle et les heures définitives de début et de fin HH:MM.",
        {'date':s,'salle':s,'debut':s,'fin':s},{'date':'2027-04-03','salle':'06B','debut':'09:40','fin':'11:05'})
    add("B7 +8 ; A2 +4 ; B7 -2 ; Z9 +6 ; A2 -4 ; C3 +1 ; Z9 -1 ; B7 +3.",
        "Agrège les mouvements par code à partir de zéro, omets les soldes nuls, trie par solde décroissant.",
        {'stock':[{'code':s,'solde':i}]},{'stock':[{'code':'B7','solde':9},{'code':'Z9','solde':5},{'code':'C3','solde':1}]})
    add("Mina Delon (poste 012, badge actif) / Pablo Neri (sans poste, badge suspendu) / Lise Vu (poste 008, badge actif).",
        "Garde l'ordre, sépare prénom et nom. Le poste est une chaîne préservant les zéros ou null si absent. Un badge suspendu est inactif.",
        {'equipe':[{'prenom':s,'nom':s,'poste':'string|null','actif':b}]},
        {'equipe':[{'prenom':'Mina','nom':'Delon','poste':'012','actif':True},{'prenom':'Pablo','nom':'Neri','poste':None,'actif':False},{'prenom':'Lise','nom':'Vu','poste':'008','actif':True}]})
    add("0006 Zéphyr: 1,5 kg / 0002 Adret: 395 g / 0021 Silex: 0,85 kg / 0011 Orme: 850 g.",
        "Retourne les colis de masse au moins égale à 850 g, sans le nom, par masse croissante puis identifiant croissant. Conserve les zéros.",
        {'colis':[{'id':s,'grammes':i}]},{'colis':[{'id':'0011','grammes':850},{'id':'0021','grammes':850},{'id':'0006','grammes':1500}]})
    add("09:00 B ouvert | 09:02 A ouvert | 09:04 B résolu | 09:05 C ouvert | 09:06 A résolu | 09:07 A rouvert | 09:09 D ouvert | 09:10 D résolu.",
        "Au dernier état de chaque ticket, donne les identifiants encore ouverts triés alphabétiquement et le nombre de tickets désormais résolus. Rouvert vaut ouvert.",
        {'ouverts':[s],'resolus':i},{'ouverts':['A','C'],'resolus':2})
    add('Commande n°08-BA. Motif intitulé « Azur "clair" ». Note entre crochets [étagère C\\4]. Emballage cadeau : non. Aucun code promo.',
        "Extrais la commande sans le préfixe n°, le titre sans les guillemets français et la note sans crochets. Conserve les caractères internes. Utilise null pour un code absent.",
        {'commande':s,'titre':s,'note':s,'cadeau':b,'promo':'string|null'},
        {'commande':'08-BA','titre':'Azur "clair"','note':'étagère C\\4','cadeau':False,'promo':None})
    add("Gare Ouest / 23:42 | Rivage / 00:17 | Anse / 00:54 | Dune / 01:10. Horaires locaux dans l'ordre, sur moins de 24 h, aucun changement d'heure.",
        "Donne les étapes après le départ, dans l'ordre, et pour chacune les minutes écoulées depuis le départ de Gare Ouest.",
        {'etapes':[{'nom':s,'minutes':i}]},{'etapes':[{'nom':'Rivage','minutes':35},{'nom':'Anse','minutes':72},{'nom':'Dune','minutes':88}]})
    add("Version 2 — envoi différé, canal mail, copies 2. Version 1 — canal sms, envoi immédiat, copies 1. Version 4 — copies 0. Version 3 — canal papier.",
        "Applique les mises à jour par numéro de version croissant, sans modifier les champs absents. Donne la dernière version et l'état final. Le booléen differe indique un envoi différé.",
        {'version':i,'etat':{'canal':s,'differe':b,'copies':i}},{'version':4,'etat':{'canal':'papier','differe':True,'copies':0}})
    add("Nord : 9 conformes, 3 refus. Est : 3 conformes, 1 refus. Sud : 0 conforme, 0 refus. Ouest : 9 conformes, 1 refus.",
        "Donne pour chaque site le pourcentage entier de conformes sur tous les contrôles du site. Utilise null si aucun contrôle. Indique aussi le nombre total de refus tous sites confondus.",
        {'pourcentages':{k:'integer|null' for k in ('Nord','Est','Sud','Ouest')},'refus':i},
        {'pourcentages':{'Nord':75,'Est':75,'Sud':None,'Ouest':90},'refus':5})
    return out


def dossiers():
    """Trois tables par archive. Deux jointures puis calcul ou arbitrage."""
    out = []
    sites = 'Aubépine Bouvreuil Coton Dune Érable Figue Grive Hibou Iris Jonc Kaki Lin Mésange Nacre Orme Prairie Roseau Sureau'.split()
    def build(k, n, headers, columns, question, solve, pos):
        r = random.Random(190013+k)
        def keys(prefix):
            return [f'{prefix}{v}' for v in r.sample(range(1000,9999),n)]
        x,y,z = [keys(p) for p in ('A','B','C')]
        refs = [y.copy(),z.copy()]
        for col in refs:
            r.shuffle(col)
        a,b,c = [],[],[]
        for j in range(n):
            va,vb,vc = [f(r) for f in columns]
            a.append([x[j],refs[0][j],*va])
            b.append([y[j],refs[1][j],*vb])
            c.append([z[j],*vc])
        # Choisir un chemin puis déplacer ses trois lignes dans des zones distinctes.
        ia = n//2
        ib = y.index(a[ia][1])
        ic = z.index(b[ib][1])
        rows = (a[ia],b[ib],c[ic])
        target = x[ia]
        ans = solve(*rows)
        parts = ["Dossier interne. Trois registres reliés par identifiants uniques. "
                 "Dans chaque registre la première ligne donne les colonnes. Les références sont exactes."]
        for table, h, idx, pct in zip((a,b,c),headers,(ia,ib,ic),pos):
            table.insert(int((n-1)*pct), table.pop(idx))
            parts.append(h+'\n'+'\n'.join(' | '.join(map(str,row)) for row in table))
        parts.append(question.format(id=target))
        out.append(dict(id=f'L{k:02}',category='long',prompt='\n\n'.join(parts),
                        expected=str(ans),evidence=rows))

    def name(r):
        return r.choice(sites)
    def clock(r):
        return f'{r.randrange(7,18):02}:{r.randrange(60):02}'
    def finish(a,b,c):
        h,m=map(int,c[1].split(':'))
        return (dt.datetime(2025,2,1,h,m)+dt.timedelta(minutes=a[2]+b[2])).strftime('%H:%M')
    build(1, 166, ['Commande | Fournisseur | Quantité | Agence',
                   'Fournisseur | Tarif | Remise fixe en centimes | Quai',
                   'Tarif | Prix unitaire en centimes | Port par commande en centimes | Zone'],
          [lambda r:[r.randrange(10,95),name(r)],lambda r:[r.randrange(80,450),name(r)],
           lambda r:[r.randrange(110,950),r.randrange(220,990),name(r)]],
          "Quel est le net à payer pour la commande {id} ? Retrouve son fournisseur puis son tarif. Multiplie le prix unitaire par la quantité, ajoute le port une fois, retire la remise une fois. Réponds uniquement par un entier en centimes.",
          lambda a,b,c:a[2]*c[1]+c[2]-b[2], (.08,.55,.92))
    build(2, 158, ['Visite | Guide | Durée de visite en minutes | Circuit',
                   'Guide | Navette | Marche en minutes | Secteur',
                   'Navette | Heure arrivée | Terminus | Places'],
          [lambda r:[r.randrange(45,180),name(r)],lambda r:[r.randrange(10,55),name(r)],
           lambda r:[clock(r),name(r),r.randrange(12,65)]],
          "Pour la visite {id}, le guide prend la navette indiquée. Il marche dès son arrivée puis assure la visite sans pause. À quelle heure finit-il ? Réponds uniquement au format HH:MM sur 24 heures avec deux chiffres par champ.",
          finish,(.73,.14,.38))
    build(3, 165, ['Tournée | Camion | Caisses à livrer | Destination',
                   'Camion | Dépôt | Capacité en caisses | Nom',
                   'Dépôt | Distance aller en km | Route | Altitude en m'],
          [lambda r:[r.randrange(110,360),name(r)],lambda r:[r.randrange(20,83),name(r)],
           lambda r:[r.randrange(12,95),name(r),r.randrange(105,998)]],
          "La tournée {id} doit livrer toutes ses caisses avec le seul camion affecté. Chaque trajet part de son dépôt et y revient, y compris le dernier. Distance retour identique à l'aller. Trouve le kilométrage minimal total. Réponds uniquement par un entier en kilomètres.",
          lambda a,b,c:((a[2]+b[2]-1)//b[2])*2*c[1], (.46,.82,.16))
    build(4, 161, ['Fabrication | Recette | Nombre de lots | Atelier',
                   'Recette | Farine | Grammes par lot | Gamme',
                   'Farine | Réserve en grammes | Grammes par sac | Origine'],
          [lambda r:[r.randrange(14,86),name(r)],lambda r:[r.randrange(210,850),name(r)],
           lambda r:[r.randrange(800,2900),r.choice([250,500,750,1000]),name(r)]],
          "Pour la fabrication {id} uniquement, utilise la recette associée, puis la réserve de sa farine. Combien de sacs entiers au minimum faut-il acheter en complément pour produire tous les lots ? Réponds uniquement par un entier.",
          lambda a,b,c:max(0,-((c[1]-a[2]*b[2])//c[2])), (.90,.25,.68))
    build(5, 165, ['Archive | Collection | Nombre de boîtes | Salle',
                   'Collection | Rayonnage | Boîtes déjà rangées | Série',
                   'Rayonnage | Capacité totale | Code de secours | Bâtiment'],
          [lambda r:[r.randrange(25,135),name(r)],lambda r:[r.randrange(51,145),name(r)],
           lambda r:[r.randrange(150,223),f'R{r.randrange(100,999)}',name(r)]],
          "Il faut ajouter les boîtes de l'archive {id} aux boîtes déjà rangées de sa collection. Utilise son rayonnage jusqu'à capacité, puis le secours pour tout excédent. Réponds uniquement par le code de secours suivi de / puis du nombre de boîtes en excès, sans espaces. Si tout tient, réponds exactement OK/0.",
          lambda a,b,c:f'{c[2]}/{a[2]+b[2]-c[1]}' if a[2]+b[2]>c[1] else 'OK/0',(.32,.68,.07))
    return out


def corpus():
    tasks = []
    for t,sol in code_tasks():
        ok, why = grade(t,sol)
        assert ok, (t['id'],why)
        tasks.append(t)
    tasks += maths()+francais()+structured()+dossiers()
    assert len({t['id'] for t in tasks}) == len(tasks) == 60
    assert Counter(t['category'] for t in tasks) == dict(zip(CATS,[20,15,10,10,5]))
    return tasks


if __name__ == '__main__':
    data = corpus()
    path = ROOT/'tasks.jsonl'
    path.write_text(''.join(json.dumps(t,ensure_ascii=False,separators=(',',':'))+'\n' for t in data),encoding='utf8')
    print(f"{len(data)} tâches, {sum(len(t.get('tests', [])) for t in data)} tests Python")
    for t in data[-5:]:
        print(t['id'],len(t['prompt']),'caractères',t['evidence'],t['expected'])
