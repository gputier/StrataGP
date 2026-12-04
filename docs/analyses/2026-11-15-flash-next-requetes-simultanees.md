# Qwen3.8 Flash-Next : requêtes simultanées sur la 5090

Banc du 15/11/2026 sur la .99 (RTX 5090 32 Go, 125,6 Go de RAM), build déployé `E:\llm\stratagp\build\strata.exe`, config `stratagp-iq3_s.json` (`--max-context 1048576`, yarn 4, `--kv int8`, `--kv-resident 32768`, `--spec 4` avec MTP).
Question : combien de sous-agents peuvent travailler en même temps sur ce service, avec `"parallel"` et `--batch-mtp`.

Conclusion : sur cette machine, les requêtes simultanées ne font pas gagner de débit. À 1M elles ralentissent tout ; à 262K elles raccourcissent l'attente du premier token, mais le travail total prend le même temps et une requête seule perd 20 %. La config reste à une requête à la fois.

## Méthode

Client : `parbench.py` (scratchpad de la session), C requêtes distinctes envoyées au même instant sur `/v1/chat/completions`, en flux, glouton, sans réflexion, 400 tokens de réponse, 3 tours par palier. Deux contenus : code synthétique (environ 4 260 tokens de prompt) et extraits de la doc du dépôt (environ 4 300 à 4 900 tokens). Débit total = tokens écrits par toutes les requêtes divisés par le temps entre l'envoi commun et la dernière fin.

## Résultats (médianes des 3 tours)

| Config | C | Débit total, code | Débit total, prose | Premier token de la dernière requête (prose) |
|---|---|---|---|---|
| Base 1M, une à la fois | 1 | 148 tok/s | 125 tok/s | 1,1 s |
| Base 1M, une à la fois | 4 | 147 | 131 | 10,1 s |
| Base 1M, une à la fois | 8 | 147 | 134 | 22,0 s |
| 1M, `parallel 4`, `--batch-mtp` | 1 | 34 | 26 | 7,6 s |
| 1M, `parallel 4`, `--batch-mtp` | 4 | 44 | 36 | 28,0 s |
| 1M, `parallel 4`, `--batch-mtp` | 8 | 46 | 37 | 71,2 s |
| 262K, `parallel 8`, `--batch-mtp` | 1 | 117 | 109 | 1,1 s |
| 262K, `parallel 8`, `--batch-mtp` | 4 | 137 | 84 à 125 | 4,5 s |
| 262K, `parallel 8`, `--batch-mtp` | 8 | 138 | 128 | 8,8 s |

## Pourquoi

- **À 1M, une requête simultanée coûte 12,38 Gio de RAM épinglée et 2,27 Gio de VRAM.** La RAM suit `--max-context` (1 048 576 cellules x 12 couches x 1 056 octets) et non `--kv-resident`. L'estimation de `setup.py` (0,59 Go par requête, `parallel_slot_gb`) ne vaut donc pas pour cette config.
- **`parallel 8` à 1M ne démarre pas.** 99 Gio épinglés à la 8e session, le 9e épinglage est refusé, puis le moteur s'arrête : `batch MTP slot 5: mtp: buffers do not fit (0 MiB of 32579 MiB VRAM free)`.
- **`parallel 4` à 1M démarre, mais en mauvais état.** Il reste 8,3 Gio de RAM libre, le stock d'experts n'est épinglé qu'en partie (31 Gio sur 47, `cudaHostRegister of the whole arena FAILED`) et le cache d'experts en VRAM tombe de 22,18 à 12,85 Gio. Tout ralentit d'un facteur 3 à 4, même une requête seule.
- **`parallel 8` à 262K tient** : 0,95 Gio de VRAM par requête, 3,09 Gio de RAM épinglée chacune, stock d'experts entièrement épinglé, cache d'experts à 15,46 Gio. Mais une requête seule perd 20 % (117 contre 148 tok/s) : cache plus petit, et un seul token d'avance par requête sous `--batch-mtp` au lieu de quatre. Le débit total plafonne au niveau de la base. Le gain se limite à l'attente du premier token (8,8 s au lieu de 22 s pour la 8e requête).

## Ce que ça veut dire pour des sous-agents

Huit sous-agents lancés ensemble finissent au même moment avec ou sans `parallel` : la carte écrit environ 130 à 147 tokens par seconde au total dans les deux cas. `parallel` les fait démarrer plus tôt mais avancer plus lentement, et il faudrait renoncer à la fenêtre de 1M de la session principale.

## Non vérifié

- Le deuxième tour d'une même conversation sous `parallel` : reprise du préfixe ou relecture complète (`server.py` refuse la sauvegarde de slot dans ce mode).
- Des requêtes d'agent réelles : prompts de 20K tokens et plus, appels d'outils, réflexion active. Le banc envoie des prompts de 4 à 5K tokens sans outils.
- `parallel 2` à 1M, et une base solo à 262K (la comparaison à 262K se fait contre la base 1M).
- La variation de 84 à 125 tok/s en prose à 4 requêtes sous 262K (deux tours lents sur trois), non expliquée.

## État laissé

Config d'origine remise sur la .99 (empreinte identique à `~/.claude/bin/strata.d/stratagp-iq3_s.json`), service Flash-Next arrêté, carte libre (261 Mio), comme avant le banc.
