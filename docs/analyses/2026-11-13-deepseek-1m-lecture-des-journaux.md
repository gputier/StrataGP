# DeepSeek à 1M de contexte : ce que disent les journaux

Relevé du 13/11/2026 sur la .99, journal du moteur `E:\llm\services\deepseek\logs\strata-ds41.log`.
Deux périodes comparées, même moteur (Xolotl build-684d), même config hors `--ctx` :

- 1M : 705 requêtes depuis la relance du 12/11/2026 à 20 h 37, une session qui a grossi de 85 000 à 697 000 tokens ;
- 256K : 5 230 requêtes d'avant la relance.

Rien n'a été modifié ni relancé pour cette lecture. Chaque piste ci-dessous est une hypothèse, avec la mesure qui la tranche.

## Ce qui est mesuré

### La vitesse d'écriture baisse avec la taille du prompt

| Taille du prompt | Écriture | Durée d'une passe | dont partie dense | dont experts | Tokens par passe |
|---|---|---|---|---|---|
| 65K à 131K | 56,8 tok/s | 60,0 ms | 26,5 ms | 29,4 ms | 3,40 |
| 131K à 262K | 55,2 tok/s | 63,7 ms | 29,8 ms | 29,8 ms | 3,52 |
| 262K à 393K | 42,2 tok/s | 63,4 ms | 32,5 ms | 26,8 ms | 2,68 |
| 393K à 524K | 43,4 tok/s | 65,1 ms | 33,4 ms | 27,7 ms | 2,83 |
| 524K à 655K | 35,3 tok/s | 68,8 ms | 40,5 ms | 24,3 ms | 2,43 |
| au-delà de 655K | 38,0 tok/s | 74,4 ms | 44,2 ms | 26,1 ms | 2,83 |

La vitesse est le nombre de tokens par passe divisé par la durée d'une passe. Deux causes s'ajoutent :

1. La durée d'une passe monte de 60 à 74 ms, et toute la hausse vient de la partie dense (l'attention sur le contexte) : 26,5 à 44,2 ms. Elle fait une marche à 524 288 tokens (33,4 puis 40,5 ms). Le code l'explique : le nombre de lignes de contexte visibles est arrondi à la puissance de deux supérieure (`ds41_dense.cpp`, ligne 2090), donc il double à ce seuil.
2. Le nombre de tokens acceptés par passe (le brouillon DSpark) tombe de 3,5 à 2,4 ou 2,8 après 262K. Cette part dépend du contenu écrit à ce moment de la session autant que de la taille : elle n'est pas attribuable au 1M sans une mesure à contenu égal.

### Le réglage 1M coûte environ 16 % par passe à taille égale

Sur la même tranche (131K à 262K tokens de prompt) :

| Config | Durée d'une passe | dense | experts | Experts trouvés en VRAM |
|---|---|---|---|---|
| `--ctx 262144` | 54,9 ms | 27,1 ms | 23,9 ms | 96,0 % |
| `--ctx 1048576` | 63,7 ms | 29,8 ms | 29,8 ms | 95,5 % |

Les experts en VRAM passent de 9,45 à 9,13 Gio. La part « experts » d'une passe prend 6 ms de plus, la part dense 2,7 ms.
Réserve : les deux périodes ne portent pas sur les mêmes conversations, et l'écriture mesurée est restée meilleure à 1M sur cette tranche (55,2 contre 50,5 tok/s) parce que le brouillon y a mieux réussi.

### Un quart du temps d'un tour part dans la lecture de petits ajouts

À 1M, 21 à 41 % du temps d'un tour est de la lecture de prompt, alors que le tour n'ajoute en médiane que 85 à 150 tokens (un retour d'outil). Le coût est presque fixe, 4 à 5 s par tour :

- au-dessus de 128 tokens neufs, le moteur prend le chemin « lot » : 33 à 53 tok/s sur les lots de moins de 512 tokens, parce que les experts du lot sont tous relus par le bus (0 trouvé en VRAM) puis le cache VRAM est rouvert (0,6 à 1,4 s) ;
- en dessous, il prend le chemin « passes » : 21 à 24 tok/s, soit environ une passe par token.

Ces deux vitesses sont les mêmes à 256K (52 et 23 tok/s) : le 1M ne les dégrade pas, sauf les petits lots au-delà de 524K (35 tok/s).

### Ce que les journaux écartent

- Le cache d'experts : 95,3 à 95,7 % de réussite à toutes les tailles, la part « experts » d'une passe ne grandit pas avec le contexte.
- Les reprises sur état « sale » (267 tours sur 705) : même durée médiane de lecture que les tours propres, à nombre de tokens neufs égal.
- Le cache de conversation : garde et reprise en 1 à 2 ms, 8 conversations pour 0,8 Go, aucune éviction.
- La mémoire : 14 Go de RAM libre, carte stable à 31,2 à 31,5 Gio.

## Pistes, de la moins chère à la plus chère

1. **Passes de lecture à plusieurs tokens.** Le chemin « passes » lit 21 à 24 tok/s alors que le code annonce des passes de `STRATA_SERVE_PASS_M` tokens (16 par défaut) à environ 40 tok/s. Notre config pose `STRATA_SERVE_PASS_BIAS=0` (routage exact pendant ces passes). À lire dans le code : pourquoi une passe ne prend qu'un token chez nous. Mesure : `turnprobe.py` de l'auteur, ajouts de 30, 60 et 90 tokens, avec et sans ce réglage, plus les 24 questions de justesse. Enjeu : 7 % du temps total de la session (970 s sur 13 700).
2. **Seuil lot contre passes.** `STRATA_SERVE_BATCH_MIN=128` et `STRATA_SERVE_STEP_MAX=96` ont été réglés le 28/10 à petit contexte. Au-delà de 524K, un petit lot tombe à 35 tok/s : le point de croisement a pu bouger. Mesure : la même sonde à 600K de contexte, seuils 128 et 192.
3. **Prêt du cache au lot court.** `STRATA_SERVE_KEEP_CACHE=1` évite de vider puis rouvrir le cache VRAM pour un lot court (0,6 à 1,4 s par tour, 260 s sur la session). Il a été éteint le 28/10 sur mesure (lecture des prompts courts 108 s contre 164). À ne rouvrir que si la piste 1 échoue, et à grand contexte seulement.
4. **Fenêtre annoncée à 524 288.** La marche de la partie dense à 524K coûte 7 ms par passe, environ 10 % d'écriture. Borner la session juste sous ce seuil garde la vitesse de la tranche 262K à 524K. C'est un arbitrage d'usage, pas un gain : la session se compacte plus tôt.
5. **Arrondi à la puissance de deux.** Supprimer cet arrondi dans le moteur lisserait la marche (33 ms à 524K, 44 ms seulement vers 1M). C'est une modification du code d'attention de Xolotl, à proposer à son auteur plutôt qu'à porter seuls.

## Contrainte

Aucune de ces pistes ne se mesure sans relancer le service. La config a `--prompt-cache 0` et le cache de conversation vit en RAM : une relance oblige la session en cours à relire tout son contexte à froid, soit plusieurs dizaines de minutes à 700 000 tokens. Les essais attendent donc un moment où DeepSeek est libre.

## Non vérifié

- La justesse du rappel à grande profondeur (retrouver un détail du début d'une session de 700K tokens).
- La lecture à froid d'un prompt de plus de 262 144 tokens : durée et pic de VRAM.
- La part de la baisse du brouillon due à la taille du contexte et non au contenu.
