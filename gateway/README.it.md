# Blackjack gateway

*[English](README.md)*

Mette un servizio compatibile OpenAI con una sola chiave (il motore Blackjack, o qualunque altro) a disposizione dei
membri di un'organizzazione.

- **Accesso con l'account dell'organizzazione**, con OpenID Connect (Keycloak o un altro provider).
- **Chiavi API personali.** Ogni membro crea e revoca le proprie da una pagina web. La chiave del motore resta sul
  server.
- **Limiti per membro**: generazioni contemporanee e token al giorno, con un default, default per gruppo e un valore
  per il singolo membro. Una richiesta che non può partire aspetta in coda.
- **Uso per membro e per modello**: una riga per richiesta con ID del modello, token, tempi ed esito, mai il
  contenuto. I membri vedono il proprio; gli amministratori vedono quello di tutti, l'attività recente e il tempo di
  inattività, e impostano i limiti.
- **Prestare la GPU e cambiare modello.** Amministratori e membri con il permesso possono spegnere il motore per usare
  la scheda per altro; riparte da solo quando la scheda resta inutilizzata per un po'. Gli amministratori possono anche
  commutare fra i motori configurati dal pannello admin.

Un processo Python (aiohttp), un file SQLite, nient'altro.

```
client ──chiave personale──▶ gateway ──chiave del motore──▶ motore (solo loopback)
browser ──────login───────▶    │
                               └──▶ provider OpenID
```

## Installazione

Python 3.11 o successivo con `venv`, e systemd per `scripts/start`.

```sh
python3 scripts/setup                 # ambiente in .venv, pacchetti fissati
scripts/test                          # motore e provider finti, senza rete
mkdir -m 700 data
cp gateway.example.toml data/gateway.toml          # poi modificarlo
( umask 077; cp PERCORSO/engine.key data/engine.key; printf '%s\n' 'SEGRETO-DEL-CLIENT' > data/oidc.secret )
scripts/start                         # unità blackjack-gateway; scripts/stop la ferma
```

`data/` contiene configurazione, segreti e database, e resta fuori da Git. Il gateway rifiuta di partire se un file di
segreto è leggibile da altri.

### Il client su Keycloak

Nel realm, *Clients → Create client*, tipo OpenID Connect.

| Impostazione | Valore |
|---|---|
| Client ID | il `client_id` di `[oidc]`, per esempio `blackjack` |
| Client authentication | On; il segreto è sotto *Credentials* e va in `data/oidc.secret` |
| Authentication flow | solo *Standard flow* |
| Valid redirect URIs | `PUBLIC_URL/auth/callback`, esatto, senza caratteri jolly |

`issuer` è `https://HOST/realms/REALM`. Il gateway usa il flusso authorization code con PKCE e legge l'identità
dall'endpoint userinfo: il `sub` stabile, più `email` e `name`.

Chiunque abbia un account nel realm può entrare. Per restringere l'accesso, conviene farlo in Keycloak.

**Gruppi.** Perché il gateway conosca i gruppi di un membro, va aggiunto al client un mapper *Group Membership* con
nome del claim `groups`, «Full group path» spento e «Add to userinfo» acceso. I gruppi servono a due cose:
`admin_groups` elenca i gruppi i cui membri sono amministratori del gateway (oppure si indicano per e-mail con
`admins`), e una tabella `[groups.NOME]` dà ai membri di un gruppo limiti di default propri. Con più gruppi vale il
valore più generoso; un limite impostato sul singolo membro prevale su tutto. I gruppi vengono letti al login.

**Diretto all'account dell'organizzazione.** Quando Keycloak fa da ponte verso un altro provider (Google Workspace,
per esempio), `idp_hint` con l'alias di quel provider manda il pulsante di accesso direttamente lì. Gli account locali
di Keycloak usano il link sotto il pulsante.

### Spegnere il motore

La sezione `[control]` della configurazione; senza, la funzione non esiste. Il gateway non ha privilegi: ferma, avvia
e osserva il motore con quattro comandi.

| Comando | Cosa deve fare |
|---|---|
| `stop_command`, `start_command` | fermare e avviare il motore |
| `status_command` | stampare lo stato del motore come fa `systemctl is-active` |
| `gpu_command` | stampare una riga per processo che usa la GPU, niente quando è libera |

Con il motore in un'unità systemd, `deploy/` contiene ciò che permette al gateway di agire su quella sola unità: scrive
`stop` o `start` in un file, e un'unità `.path` di systemd, eseguita da root, reagisce.

```sh
install -d -o UTENTE-DEL-GATEWAY -m 700 data/control
cp deploy/blackjack-engine-control.path deploy/blackjack-engine-control.service /etc/systemd/system/   # adattare percorsi e nome dell'unità
systemctl daemon-reload && systemctl enable --now blackjack-engine-control.path
```

### Cambiare modello

Il pannello mostra da quanto il servizio è inattivo, le richieste negli ultimi 5, 15 e 60 minuti
e i soci con richieste in corso o in coda. L’uso è diviso per modello; le righe anteriori alla
migrazione restano nei totali sotto «Senza ID». Quote e limiti di concorrenza valgono fra tutti i modelli.

Attivare `switch_command` e le sezioni `[models.KEY]` di `gateway.example.toml`. Installare
`deploy/switch-engine` come eseguibile di root in una cartella non scrivibile dal gateway.
Adattare checkout, unità e indirizzo; servono entrambe le release e la chiave standard `endpoint.key`.
Aggiungere il percorso assoluto come terzo argomento di `engine-control` in `ExecStart` di
`blackjack-engine-control.service` e ricaricare systemd. Sono ammessi solo i profili elencati nello script.

La conferma interrompe le generazioni in corso e in coda. Se l’attività è cambiata, occorre
aggiornare la pagina e ricontrollare. I client ricevono `503 model_switch` o un errore nello stream.
Lo script scrive un drop-in di systemd, verifica disponibilità e ID richiesto e ripristina il profilo
precedente in caso di errore. Le cache dei prefissi restano separate; gli ID di Responses scadono al riavvio.

### Rete

Il gateway parla HTTP e ascolta su loopback. Va esposto attraverso ciò che la rete prevede: un reverse proxy con TLS,
oppure `host` su un indirizzo raggiungibile solo da una rete fidata. `public_url` è l'indirizzo che i membri usano;
con `https://` il cookie di sessione è marcato `Secure`. Un reverse proxy non deve bufferizzare le risposte,
altrimenti lo streaming arriva a blocchi.

Il motore deve essere raggiungibile solo dal gateway, e la sua chiave non va data a nessuno: chi la possiede scavalca
limiti e registrazione dell'uso.

## Uso

**I membri** aprono `PUBLIC_URL`, accedono, creano una chiave (mostrata una volta sola) e configurano il client con
base URL `PUBLIC_URL/v1` e quella chiave. La pagina della guida (`/guida`) si aggiorna automaticamente in base al
modello attivo, mostrando ID, limiti, modalità supportate, livelli di reasoning, default di campionamento ed esempi per
i client.

**Gli amministratori** hanno una pagina con lo stato del motore, ciò che è in corso e in coda, i totali di oggi, uso e
limiti di ogni membro, l'andamento per giorno e le ultime richieste. Lo stesso da riga di comando:

```sh
.venv/bin/python -m gateway data/gateway.toml members
.venv/bin/python -m gateway data/gateway.toml limits socio@example.org --parallel 0 --daily-tokens 2000000
.venv/bin/python -m gateway data/gateway.toml limits socio@example.org --can-pause
.venv/bin/python -m gateway data/gateway.toml usage 30
.venv/bin/python -m gateway data/gateway.toml issue servizio@example.org     # una chiave per un account che non passa dal login
```

## Comportamento

- **Limiti.** Una richiesta parte se il motore ha una lane libera e il membro è sotto il suo numero di generazioni
  contemporanee; altrimenti aspetta fino a `queue_seconds` (15 minuti di default), poi riceve 429. Una lane che si
  libera va al membro in attesa che ha meno generazioni in corso, così chi è senza limite non scavalca la coda.
- **Attese lunghe.** Un'attesa può durare minuti: tutte le lane occupate, il motore che legge un prompt molto lungo,
  oppure una richiesta che tiene una lane mentre il motore fa posto al suo contesto
  ([le sue code](../docs/engine.it.md#conversazioni-contesto-e-code)). A un client in streaming il gateway apre subito la risposta e scrive una riga di commento (`: keep-alive`)
  ogni `keepalive_seconds`, così né il client né un proxy chiudono la connessione per inattività. A risposta aperta,
  un rifiuto arriva come ultimo evento dello stream con un oggetto `error`, non come stato HTTP.
- **Quota giornaliera.** Conta i token generati dalla mezzanotte locale. Si controlla prima di partire: la richiesta
  che supera la quota viene completata, la successiva riceve 429.
- **Il conteggio dei token** viene dal campo `usage` delle risposte del motore. Per le risposte in streaming il gateway
  chiede sempre al motore il blocco finale con l'uso e lo toglie quando il client non l'aveva chiesto; per il resto
  richieste e risposte passano invariate.
- **Interruzione.** Quando un client chiude la connessione il gateway chiude quella verso il motore, che cancella la
  generazione.
- **Motore spento.** Lo spegnimento chiede una conferma, ferma il motore e da quel momento ogni richiesta API riceve
  503 `engine_paused`, che dice chi l'ha spento. Mentre è spento il gateway guarda la GPU: quando nessun processo l'ha
  usata per `idle_minutes` di fila (30 di default) riavvia il motore. Chi può spegnere può anche riaccendere subito;
  il caricamento può richiedere alcuni minuti. Lo spegnimento resta valido anche dopo un riavvio del gateway.
- **Manutenzione.** Un admin (pulsante nelle pagine, oppure `python -m gateway CONFIG maintenance EMAIL|off`) chiude
  l'API a tutti tranne che alle proprie chiavi, per provare un aggiornamento sul motore acceso: gli altri ricevono 503
  `maintenance`.
- **Dati.** Chiavi e sessioni sono salvate come SHA-256. Le righe d'uso contengono solo metadati.

## Codice

| | |
|---|---|
| `gateway/proxy.py` | Il lato API: chiave, limiti, inoltro, uso. |
| `gateway/gate.py` | Chi può generare adesso: lane, limite per membro, coda. |
| `gateway/control.py` | Spegnimento, riaccensione e cambio modello del motore. |
| `gateway/web.py` | Pagine per membri e amministratori. |
| `gateway/oidc.py` | Login OpenID Connect. |
| `gateway/store.py`, `config.py`, `app.py`, `__main__.py` | Database, configurazione, assemblaggio, riga di comando. |
| `deploy/` | Unità systemd e script che fermano, avviano e commutano l'unità del motore. |
| `tests/` | Test end-to-end con un motore e un provider finti. |

Tutti i moduli qui sopra stanno nella directory del pacchetto `gateway/` (quindi `gateway/proxy.py` è
`gateway/gateway/proxy.py` dalla radice del repository).
