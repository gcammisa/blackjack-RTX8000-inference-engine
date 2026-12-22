# Avviare il servizio

*[English](usage.md)*

Qui si assume che i passi di build in [install.it.md](install.it.md) siano fatti.

## Avvio del servizio

### Qwen4 (`bjn-sm75`)

```sh
tools/qualify.sh .build/build/bjn-sm75 first     # ~35 minuti, GPU libera
scripts/release .build/build
scripts/start                                    # http://127.0.0.1:8094/v1
curl -fsS http://127.0.0.1:8094/health                       # {"ready": true} quando caricato
curl -fsS -H "Authorization: Bearer $(cat .build/api/endpoint.key)" http://127.0.0.1:8094/v1/models
```

- **`tools/qualify.sh`** vuole la scheda libera e impiega circa 35 minuti. Nessuna riga deve finire in `FAILED`.
  Confronta i token greedy con il binario rilasciato; alla prima installazione non c'è ancora un rilascio e la build
  viene confrontata con sé stessa. Due controlli rigiocano una lunga sessione agentica registrata, un file privato che
  non fa parte del repository (`history` in `site_config`): senza quel file vengono saltati e i token si confrontano
  sui prompt canonici.
- **`scripts/release`** copia il binario in `.build/release/` e scrive `release.json` con gli SHA-256 di motore,
  encoder delle immagini, proiettore, manifest dei pack e indice. Il servizio rifiuta di partire se uno non corrisponde.
  Il rilascio precedente resta come `bjn-sm75.previous`.
- **`scripts/start`** avvia l'unità systemd transitoria `blackjack-engine`. Impostazioni, come variabili d'ambiente:
  `BJN_PORT` (8094), `BJN_HOST` (indirizzo di ascolto, `127.0.0.1`), `BJN_POOL` (token di contesto condivisi fra tutte
  le conversazioni, 1.605.632), `BJN_CTX` (richiesta più grande, 520.000), `BJN_LANES` (generazioni insieme, 4),
  `BJN_ENCODER` (`gpu` o `cpu`), `BJN_EXTRA` (altre opzioni di `service/api_server.py`). L'unità non torna su dopo un
  riavvio; per farlo, installa un'unità che lanci `scripts/serve` con le stesse opzioni.
- **`scripts/stop`** ferma il servizio. Prima di uscire il motore salva le conversazioni su disco e le riprende
  all'avvio successivo.

**Chiave.** Al primo avvio il servizio crea `.build/api/endpoint.key` (casuale, modo `0600` in una directory `0700`):
è il bearer che i client presentano. Per usare una chiave scelta da te, scrivila in `.build/api/shared.key` (da 4 a
127 caratteri stampabili, stessi permessi); `scripts/start` la usa quando c'è.

**Rete.** Il servizio parla HTTP e ascolta su loopback. Per raggiungerlo da altre macchine metti davanti quello che usa
la tua rete (una VPN, un proxy TLS, il [gateway](../gateway/README.it.md)) oppure imposta `BJN_HOST` su un indirizzo
raggiungibile solo da una rete fidata. `GET /health` è l'unica rotta senza autenticazione.

Configura i client con `http://HOST:8094/v1`, il bearer e il modello `qwen4-35b-a3b-abliterated-q6`. Vedi
[api.it.md](api.it.md).

### NemoChonk

Dopo `scripts/release-nc .build/build-nc`, qualifica a scheda libera e avvia il servizio con il profilo NemoChonk:

```sh
.build/venv/bin/python tools/nc_qualify.py --binary .build/release-nc/bjn-nc \
  --model "$(python3 service/site_config.py nc_model)" --long-ids LONG_PROMPT.txt
scripts/serve --model nemochonk --pool 2097152 --ctx 520000 --lanes 4
```

`tools/nc_qualify.py` controlla il protocollo del motore, riuso del prefisso, checkpoint, parcheggio in RAM host,
scarico su disco, salvataggio e ricarica, cancellazione, concorrenza con seed, pressione del serbatoio e cache KV
ibrida VRAM/host; poi il servizio HTTP su un serbatoio pieno (health, modelli, chat in streaming e non, Responses,
tool call, output strutturato, `min_p`, riconoscimento immagini, quattro stream concorrenti, salvataggio su SIGTERM).
`scripts/serve` esegue il servizio in primo piano; per un'unità persistente, installane una che lo lanci con queste
opzioni.

## Chiamare l'API

Il servizio parla il formato di OpenAI su `http://HOST:8094/v1` con `Authorization: Bearer CHIAVE`. Elenco completo
di cosa è supportato, livelli di thinking, default di campionamento, immagini e tool: [api.it.md](api.it.md).

```sh
curl -fsS http://127.0.0.1:8094/v1/chat/completions \
  -H "Authorization: Bearer $(cat .build/api/endpoint.key)" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-abliterated-q6","messages":[{"role":"user","content":"Say hi in one word."}]}'
```

Più comodo: punta un client OpenAI qualsiasi a `http://HOST:8094/v1` con il bearer e l'ID del modello, oppure metti
davanti il [gateway](../gateway/README.it.md) per dare ai soci chiavi personali.

## Prove e qualifica

- **Senza GPU**: `python3 -m unittest discover -s service/tests` e `(cd gateway && scripts/test)`.
- **Servizio end-to-end**: `tools/api_check.py` avvia il servizio su una porta privata e prova tool call, output
  strutturato, streaming, riuso della cache fra turni, utenti concorrenti, disconnessione del client e riavvio.
- **Qualifica dei motori**: `tools/qualify.sh` per Qwen4, `tools/nc_qualify.py` per NemoChonk.
- **Strumenti di prestazioni e carico**: `tools/` (vedi [engine.it.md](engine.it.md#strumenti)).

## Aggiornare e tornare indietro

- **Motore Qwen4 (`bjn-sm75`)**: compila in una directory nuova, esegui `tools/qualify.sh`, poi a servizio fermo
  `scripts/release` e `scripts/start`. Per tornare indietro, copia `bjn-sm75.previous` e `release.previous.json` sopra
  i nomi correnti in `.build/release/`. Le conversazioni salvate su disco appartengono al layout del motore che le ha
  scritte: un motore con un altro layout della cache KV le ignora, e ogni conversazione rilegge il proprio prompt una
  volta.
- **Motore NemoChonk (`bjn-nc`)**: ricompila in una directory nuova, esegui `tools/nc_qualify.py` a scheda libera, poi
  `scripts/release-nc` e riavvia il servizio. Per tornare indietro si usano `bjn-nc.previous` e
  `release.previous.json` in `.build/release-nc/`.
- **Modello**: nuovi file GGUF con la stessa architettura e pack in directory nuove per Qwen4 (i convertitori rifiutano
  di sovrascrivere; punta `.build/site.json` lì), poi `scripts/release` o `scripts/release-nc`. Un modello diverso
  cambia i token emessi e richiede un confronto di qualità con il riferimento, non solo la qualifica.

## Registro delle velocità

`scripts/speeds 10` mostra le ultime generazioni completate: orario, endpoint, token, tempo al primo token, token al
secondo. Il registro è `.build/api/request-speeds.jsonl`, privato, solo metadati.
