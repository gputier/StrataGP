# StrataGP face à l'amont Strata 0.2.13, comparatif du 12/11/2026

Relevé fait par lecture de code et de notes de version (`git log`, `git diff`, `git merge-tree`), sans build ni mesure.
Les gains chiffrés de l'amont viennent de ses messages de commit et de ses notes : ils sont lus, pas mesurés sur la .99.

## Verdict

Trois modèles tournent sur la .99, et la réponse diffère pour chacun.

- Ornith (moteur q36, port 8090) : notre version n'est pas dépassée. L'amont (Niko1221/Strata) n'a mis que 16 lignes
  dans q36 et rien chez lui n'accélère notre chemin par défaut.
- Qwen3.8-Flash-Next IQ3_S (port 8080, le `strata` par défaut) : il tourne sur le même build StrataGP, donc sur le
  moteur de la 0.1.45, et là nous avons un mois de retard. C'est le modèle sur lequel l'amont travaille : 463 commits
  sur `generate.cpp`, `src/prefill`, `src/spec` et `src/core`, un nouveau brouillon (DFlash2), des correctifs de cache
  de conversation.
- DeepSeek (Xolotl, port 8150) : l'amont a son propre moteur, mais il ne lit pas notre modèle.

L'amont a pris 3 714 commits et 23 versions entre notre base `v0.1.45` et `v0.2.13`. Le gros va à une application de
bureau, un Terminal, des installeurs, Mac, AMD, Intel et DGX Spark, sans objet pour nous.

Ce qui vaut pour les trois modèles tient en un petit lot côté serveur (appels d'outils). Une remise complète sur la
0.2.13 se justifie par Flash-Next et par le moteur DeepSeek, pas par Ornith.

## État des lieux

- Base commune : `v0.1.45` (16/10/2026). Notre `main` : 92 fichiers, 12 910 lignes ajoutées (Ornith sur q36, pool CPU,
  profil d'experts, part PCIe, tests).
- Amont : dernière version `v0.2.13.1` (09/11/2026), 3 299 fichiers touchés jusqu'au tag `v0.2.13`. Il ne connaît pas
  Ornith : aucun fichier, aucune issue.
- Services de la .99 (lus dans `~/.claude/bin/strata.d/`, non relus sur la machine), un seul chargé à la fois :
  - Qwen3.8-Flash-Next IQ3_S, `stratagp-iq3_s.json`, port 8080, `E:\llm\stratagp\build\strata.exe`, 1M de contexte,
    `--spec 4`, tête de brouillon française `mtp-fr-ms`, cache de conversation 16 Gio sur 8 emplacements ;
  - Ornith-1.5-122B IQ3XXS-IQ4XS, `stratagp-ornith.json`, port 8090, même build, moteur q36, `--max-context 409600`,
    YaRN 2, KV q4, sans MTP ni `parallel` ;
  - DeepSeek-V4.1-1017 XQ V4, sous Xolotl, port 8150.

## Qwen3.8-Flash-Next : là où nous sommes en retard

Tout ce qui suit est lu dans les notes de l'amont, mesuré sur d'autres cartes, le plus souvent sous Linux. La RTX PRO
5000 (sm_120, comme la 5090) est le témoin le plus proche. Rien n'est mesuré sur la .99.

- DFlash2, brouillon par défaut depuis la 0.2.10 à la place de MTP. Sur RTX PRO 5000 en IQ3_S : +7,9 % en glouton,
  +6,2 % sur réponses courtes échantillonnées, +1,4 % sur longues (2K tokens) ; à peu près 0 en longue session d'agent
  sur DGX Spark. La 0.2.12 ajoute un DFlash2 réglé (+2,4 %), la 0.2.13 de nouveaux défauts par carte (+2,8 %).
  Inconnue de taille : notre tête MTP française (`mtp-fr-ms`, acceptation 0,73) n'a pas d'équivalent DFlash2, et
  l'amont ne dit rien du français.
- Bornage de l'arrêt (#4677, étendu à CUDA après la 0.2.13 par `13eedf552`) : la conversation gardée est exactement ce
  que le client a reçu. Sans lui, 4 reprises sur 16 retombaient sur un point de reprise plus ancien (4 R9700). C'est
  le sujet de notre #127, traité chez nous côté serveur.
- Correctifs du cache de conversation (#3493, #1503, #2526) et de la mémoire épinglée sous Windows (`4f74de9cd`).
- Noyau expert fusionné `75afe3f4a` : +0,5 à +0,9 % de décodage, bit à bit identique, par défaut sur sm_120.
- Réservé à Linux, donc sans effet chez nous : GDN sur tensor cores (+2 à +6 % en lecture), requêtes parallèles
  (x1,45 à 8 requêtes), split toutes cartes.

Le seul moyen d'en profiter est de remettre le fork sur la 0.2.13 : ces gains sont répartis sur des centaines de
commits de `generate.cpp`, ils ne se cueillent pas un par un.

## À reprendre (défauts réels chez nous, corrigés chez l'amont)

1. `"tool_call_recovery": true` dans la config du serveur. Aucun code à écrire : l'option existe chez nous, éteinte par
   défaut (`serve/server.py:3247` et `:7178`), et notre config ne la pose pas. L'amont l'a allumée par défaut en 0.2.8
   (`3fcb2106d`). Sa mesure : 98,3 % des appels d'outils lus comme voulu contre 92,9 %, sur 1 462 tours de Qwen3.8 sous
   Claude Code. Chez nous, la campagne du 11/10/2026 sur Flash-Next n'a vu ni écart de vitesse ni écart de réussite
   (5 appels sur 5 dans les deux cas) : cinq appels ne mesurent pas un taux, et Ornith n'a jamais été mesuré.
2. `serve/frontend.py` de la 0.2.13, en remplacement du nôtre, resté identique à la 0.1.45. Il porte une quinzaine de
   correctifs du parseur d'appels d'outils : arguments JSON abîmés réparés (`d71132738`, #4427), écriture de fichier
   tronquée quand le contenu cite les balises fermantes (#4701, #5040), appels cités dans un bloc de code qui ne
   s'exécutent plus (#4702, #4703), résultats d'outils remis dans l'ordre des appels par `tool_use_id` (`95381770f`,
   #4832). Mêmes signatures, les attributs lus par notre serveur existent. Ne pas activer `declared_only`.
3. Quatre petits correctifs de `serve/server.py`, repris un par un :
   - `247397800` (#4838) : sur dépassement de contexte, le message reprend la formule d'Anthropic, et Claude Code
     compacte au lieu de réessayer trois fois (+28 lignes).
   - `c08fd2ecc` (#4271) : une écriture SSE bloquée 60 s vaut déconnexion. Sans lui, un client figé retient le moteur
     et fait attendre les sous-agents (+9 lignes, fusion propre).
   - `b3c633868` (#5044) : un octet non UTF-8 sur la sortie du moteur tue le fil lecteur sous Windows (2 lignes,
     `errors="replace"` aux `Popen` de `server.py:860` et `:2359`).
   - `b776e1cd0` (#4479) : un `print` bloqué par une console Windows retient une requête. Utile seulement si le serveur
     tourne dans une fenêtre console (non vérifié).
4. `31c3a16f4` (#4590), dans le moteur : la pénalité compte les 64 derniers tokens du prompt au lieu de la réponse
   (`src/qwen35/q36_engine.cu:4663`, `hist = ids`). La fiche Ornith impose `presence_penalty` 1,5, donc la fin du prompt
   est pénalisée dans la réponse. Une ligne, mais elle change les sorties. Piège : notre reprise « clôture du
   raisonnement » (#127) aurait besoin de l'équivalent de la clé `pen_from` de l'amont, environ 20 lignes (non vérifié).
5. `dd63f88fd` (#4708) : l'échauffement écrit au-delà du cache KV quand le morceau de prompt égale le contexte. Présent
   chez nous (`q36_engine.cu:3681-3687`), inatteignable avec nos réglages (4096 contre 409 600). Quatre lignes, à prendre
   par sûreté.
6. `d7f7d9677` (11/11, après la 0.2.13) : la table d'identifiants de lignes du MMQ de q36 est allouée au plus juste,
   et les noyaux de llama.cpp lisent jusqu'à 57 octets au-delà (311 lectures invalides sous compute-sanitizer chez
   l'amont). Jamais de plantage observé, mais un accès illégal est possible si la table finit un bloc. 11 lignes dans
   `q36_engine.cu`, à vérifier contre notre chemin de lecture du prompt.
7. `bbf97633c` (10/11) : le STOP d'une requête qui finit tôt ne lève plus d'exception quand le moteur est en cours
   d'arrêt sur un autre fil (12 lignes de `serve/server.py`).

## À mesurer avant de décider

- `75afe3f4a` : gate, up, SwiGLU et q8_1 en un seul lancement GPU, bit à bit identique, actif par défaut sur sm_120, dans
  `native_expert_grouped` que q36 appelle. Gain lu : +0,5 à +0,9 % de décodage sur une RTX PRO 5000 en IQ3_S. Non vérifié
  qu'il s'active pour l'IQ3_XXS d'Ornith.
- Lignes gate/up fusionnées du pool CPU (`b0b0348c2`, éteint par défaut, `STRATA_IQ512_FUSED_MAX`) : 1,27 à 1,34 fois
  plus rapide à 2 ou 3 tokens sur Zen 4, perte à un token, mêmes bits que notre noyau #74. Ne sert que si un expert voit
  2 tokens ou plus. Notre config Ornith n'a ni MTP ni `parallel` : en décodage un expert ne voit qu'un token, donc ce
  candidat ne vaut rien en l'état. Il tire en plus une chaîne de huit commits amont.
- `794092c46` (#5715, après la 0.2.13) : q36 refuse au démarrage, avec une phrase claire, un contexte que la carte ne
  tient pas. Confort, pas un défaut chez nous.
- `vpdpwssd` à la place de `madd` puis `add` (`6368dc68a`) : une ligne à porter à `iq_avx512.cpp:221`, mêmes entiers.
- VRAM libre sous Windows (`3100ca05e`) : l'amont note que `cudaMemGetInfo` ne voit que son processus sous WDDM
  (30 994 Mio lus contre 24 348 réels quand un autre programme tient 6 Gio). q36 lit la VRAM par cet appel
  (`q36_engine.cu:3743`, `:3786`, `:5066`). Si ComfyUI ou un autre moteur tient la carte, notre placement peut être faux.

## Sans objet pour Ornith

- DFlash2 (le nouveau brouillon par défaut) : écrit pour Qwen3.8-Flash-Next, hidden 2560, absent de `src/qwen35`.
- Split « toutes cartes » : autre moteur, Linux, au moins deux cartes identiques.
- Cache de conversation sur disque, `STRATA_ROUTE_PRIOR`, requêtes parallèles Linux, GDN sur tensor cores : chemin
  Flash-Next (`generate.cpp`, `src/prefill`, `src/spec`). q36 ne passe par `generate.cpp` que pour l'aiguillage de
  famille (`:2136-2149`).
- Noyaux CPU AVX-512 nouveaux : IQ4_XS en gate/up (le nôtre est en down), gathers réservés à Intel, IQ1_M, plan de
  workers (q36 passe un compte explicite).
- Correctifs « réponses mélangées » (replicas), mode batch, DeepSeek, Host, Origin et clé API (déjà chez nous).
- `#3911` et `#3368` : l'un est inatteignable chez nous, l'autre vise du code que nous avons supprimé.

## Coût d'une remise à niveau complète sur la 0.2.13

`git merge-tree main v0.2.13` : 18 fichiers en conflit sur les 30 que les deux côtés ont touchés.

- `CMakeLists.txt` : l'amont l'a éclaté en `cmake/*.cmake` (1 669 lignes retirées). Nos cibles q36 sont à reloger, c'est
  de la réécriture.
- Pool CPU : le plus gros doublon. Nous l'avons refait (+140 lignes dans `pool.cpp`), l'amont aussi (+592). Conflits :
  7 hunks dans `native_expert.cpp`, 6 dans `pool.cpp`, 4 dans `iq_avx512.cpp`. Deux lecteurs de `STRATA_POOL_CORES` à
  départager.
- Lot géométrie Ornith obligatoire à reporter : l'amont garde `ff[MAXT][FF]` avec FF=640
  (`v0.2.13:include/strata/kernels/cpu/pool.hpp:365`), qui déborde à n_ff=1024.
- `generate.cpp` (5 hunks, notre refactor PCIe contre sa nouvelle règle `pcie_share_rule.hpp`), `setup.py` (10 petits
  hunks), `serve/server.py` (5 hunks), `q36_engine.cu` (4 petits hunks).
- Les 12 fusions automatiques ne prouvent rien : le 30/09, une fusion propre avait laissé des doublons silencieux.

Ce coût ne se justifie pas par Ornith seul. Il se justifie par Flash-Next, et par le moteur DeepSeek de l'amont si on
le veut à côté de q36. La méthode des cinq redémarrages précédents reste la plus sûre : partir du tag, puis reporter le
lot Ornith (50 fichiers nouveaux, 42 éditions), plutôt que fusionner.

## Le moteur DeepSeek de l'amont (`strata-dsv41`) face à Xolotl

- Ce que c'est : un binaire à part dans le dépôt de Niko (`src/dsv41`, 98 fichiers, 269 commits, porté de Project Maya),
  servi par le même `serve/server.py`. Avec une remise sur la 0.2.13, on le compile par `-DSTRATA_BUILD_DSV41=ON`.
- Le blocage : il ne lit pas notre modèle. Notre fichier est le quant XQ V4 d'IndrasMirror (experts ternaires, 152 Gio).
  Le sien lit MXFP4, IQ1_M, IQ2_XXS, IQ2_XS et trellis ; aucune trace de ternaire dans `src/dsv41` ni dans
  `tools/dsv41/pack_gguf.py`. Il faudrait le jeu ISTA-DAS 2.00 bpw (257 Go) ou 2.25 bpw (274 Go), qui n'est pas la
  variante « Uncensored ».
- Vitesse : aucun chiffre amont sur une 5090 32 Go. Le plus proche, un rapport d'utilisateur sur une RTX 4090 48 Go et
  128 Go de RAM : 40 tok/s en écriture, 141 à 615 tok/s en lecture. Xolotl chez nous : 51 à 54 tok/s en court, 25 à 28 à
  30K de contexte, 397 tok/s en lecture d'un prompt neuf de 28K (mesures du 28/10).
- Ce qu'il a de mieux : conversations parquées sur disque et reprises après redémarrage, prompt système partagé entre
  agent et sous-agents, `--parallel` jusqu'à 8, lecture d'images, suivi quotidien. Pour le scénario de notre crash #136
  (annulation pendant la lecture d'un prompt), il a un commit dédié (`cffd24083`), non testé chez nous.
- Ce qu'on perdrait : le quant XQ et son fichier de rang, nos réglages de routage, le patch des deux miroirs. Chez lui
  `--parallel` n'a jamais tourné sous Windows. Notre contexte de 262 144 est juste à son plafond testé (256K).

Plan du banc qui trancherait, à lancer sur accord (ressource partagée, service DeepSeek coupé pendant les mesures) :

1. Vérifier la place sur la .99, puis télécharger ISTA-DAS 2.00 bpw, l'Engram et le brouillon DSpark (257 Go).
2. Compiler `strata-dsv41` de la 0.2.13 pour sm_120 dans un dossier à part, sans toucher à `E:\llm\xolotl`.
3. Rejouer le banc de justesse des 24 questions par `/v1/messages`, critère 24/24.
4. Mesurer contre Xolotl, bras alternés, trois passes : écriture en court et à 30K, lecture d'un prompt neuf de 28K,
   tour de 800 tokens ajoutés, reprise après le passage d'un sous-agent, contexte de 143K (celui du crash #136).
5. Décider : on ne bascule que si la justesse tient et si le débit en session d'agent ne recule pas.

## Non vérifié

- La config réellement servie sur la .99 (lue dans la copie du Mac) et les variables posées au lancement.
- Le nombre de tokens par expert en production, qui décide de l'intérêt des lignes fusionnées.
- L'activation de `75afe3f4a` pour l'IQ3_XXS à la géométrie d'Ornith.
- Que Claude Code envoie les résultats d'outils parallèles dans l'ordre de fin (justification amont de `95381770f`).
- Le pre-tokenizer annoncé par le pack Ornith (ne pas reprendre `1e88e88c5` et `37e91bfdb` sans le lire).
- Aucun test ni build n'a tourné : les comptes de conflits viennent de `git merge-tree`.
