# I motori

*[English](engine.md)*

Blackjack contiene due motori CUDA per una sola scheda, Turing (SM75, 48 GB):

- **`bjn-sm75`** (`engine/`): Qwen4-35B-A3B da pack nativi.
- **`bjn-nc`** (`engine-nc/`): NemoChonk Nano 95B-A7B dai GGUF Maya-M, con torre visiva BF16 integrata.

Ne gira uno alla volta. Entrambi lavorano a ID di token: tokenizer, template di chat e protocollo OpenAI stanno in
`service/`.

## `bjn-sm75` (Qwen4-35B-A3B)

### Il modello

`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, tier `UD-Q6_K_XL` — anche il riferimento di qualità: qualunque formato
esegua, il motore non deve perdere qualità rispetto a questo file valutato da un'implementazione indipendente.

| Tensori | Tipo |
|---|---|
| Esperti instradati (gate, up, down dei 40 layer) | Q6_K |
| Matrici dense, testa, embedding, blocco del drafter | Q8_0 |
| Tabella n-gram `per_layer_token_embd`, da sola nel secondo shard | Q8_0 |
| Norme, bias, router | F32 |
| Indexer dell'attenzione | BF16 |

Architettura, dalla release ufficiale: 40 blocchi di larghezza 2.048, in gruppi di tre Gated DeltaNet e un blocco di
attenzione sparsa. Ogni blocco ha una mixture of experts: 256 esperti instradati, i migliori 8 più uno condiviso,
larghezza interna 512. L'attenzione ha 16 teste di query e 2 teste chiave/valore da 256, e un indexer che sceglie 512
blocchi da 4 token in tutto il contesto. Quattro stream residui (hyper-connection, rango 256). Un embedding n-gram entra
al secondo layer. Un blocco a parte (MTP) propone i token successivi. Vocabolario 248.320, contesto fino a 1.048.576.

Il percorso di un token:

1. **Ingresso.** L'embedding, ripetuto su quattro stream. Al blocco 1 la tabella n-gram: hash degli ultimi due e tre
   token scelgono 16 righe, che vengono proiettate, pesate contro gli stream e passate in una convoluzione a finestra 4.
2. **Hyper-connection.** Prima di ogni attenzione e di ogni FFN un mixer normalizza gli stream, applica una proiezione
   a basso rango e riduce i quattro stream a una media pesata; il risultato dell'operazione viene reiniettato in tutti
   e quattro.
3. **Gated DeltaNet** (30 blocchi). Uno stato ricorrente per testa, aggiornato token per token: non è una cache che si
   allunga, per tornare indietro serve una copia.
4. **Attenzione sparsa** (10 blocchi). Le chiavi sono raggruppate a quattro a quattro in un indice; un token dà un
   punteggio a ogni gruppo, tiene i migliori 512 e guarda solo le loro celle. Il punteggio cresce con il contesto anche
   se l'attenzione in sé no.
5. **FFN.** Il router sceglie 8 esperti; loro e l'esperto condiviso vengono sommati.
6. **Drafter.** Legge il residuo prima del mixer finale e il token appena scelto, e propone ciò che segue.

### I pack

Il motore non legge i GGUF. `scripts/convert-model` scrive:

- **`matrices.pack`** (25,8 GB): tutto tranne gli esperti instradati, con i piani di ogni tensore (codici, scale)
  separati e allineati. Contiene la tabella n-gram (21,8 GB), che il motore mappa dalla RAM; il resto va in VRAM.
- **`experts.pack`** (26,4 GB): i 256 esperti dei 40 layer, con gate e up accoppiati blocco per blocco perché vengono
  letti insieme.
- **`q6xl.index`**: testo; tipo, forma e offset dei piani di ogni tensore, e gli hash dei due manifest. Il motore
  rifiuta un indice che non corrisponde ai suoi pack.

Niente viene riquantizzato: i byte quantizzati cambiano ordine, e ogni tensore scritto è verificato per hash contro il
GGUF. I layout sono descritti da `convert/matrix-pack-v0.json` e `convert/expert-pack-v0.json`.

### Memoria

Circa 27 GB di pesi in VRAM più i buffer di lavoro: 31,6 GB con quattro lane. Il motore calcola direttamente sui codici
quantizzati e accumula in FP32. La cache KV è a 6 bit con scale FP16: 9.856 byte per token di contesto, indice
compreso, quindi il serbatoio di default da 1.605.632 token (tre conversazioni da 500.000 e una più piccola) porta il
motore a circa 45,8 GiB dei 48 della scheda, accanto a 1 GiB di encoder delle immagini. La tabella n-gram resta in RAM:
per ogni token la CPU legge 16 righe e le carica sulla scheda.

### Come lavora

- **Lettura del prompt.** I token noti si leggono a blocchi fino a 2.048 righe: le proiezioni dense e gli esperti
  girano sui tensor core sull'intero blocco, mentre lo stato ricorrente e l'attenzione avanzano lungo le righe in
  ordine. Un prompt che comincia come una conversazione già presente nel motore riparte da quella (cache del prefisso),
  dallo stato vivo o da un checkpoint dello stato ricorrente.
- **Decode.** A ogni ciclo il drafter propone uno o due token, il secondo solo quando è sicuro. Il tronco poi verifica
  l'ultimo token e le bozze come righe di un solo passo, condividendo le letture dei pesi densi, e tiene le bozze che
  coincidono con ciò che il modello ha scelto. Il drafter sceglie fra una shortlist di 32.768 token più i token già
  visti nella conversazione. Ciò che il modello emette non dipende mai dal drafter.
- **Campionamento.** La GPU elenca i logit che possono essere scelti; la scelta avviene sull'host (`sampler.hpp`, con il
  test `sampler_test.cpp`) ed è uguale a quella fatta sull'intera riga. Con il campionamento una bozza è estratta dalla
  distribuzione del drafter e verificata per rigetto, così la distribuzione emessa è quella del modello.
- **Seed.** Una richiesta con seed dà la stessa risposta a freddo, ripresa dalla cache e qualunque cosa la sessione
  abbia generato prima. Per questo ogni riga di un prompt lascia al drafter gli stessi valori comunque sia stata letta
  (a blocco o a passo). Chi cambia la lettura del prompt o il drafter deve conservare la proprietà: la controllano
  `tools/seed_history.py` e `tools/seed_repeat.py`.
- **Decode insieme.** Le richieste che stanno generando condividono il passo di decode: ognuna dà le sue righe (ultimo
  token e bozze, al più quattro), fino a dodici righe per passo, e i pesi densi si leggono una volta per tutte. Stato,
  contesto e posizione sono quelli della conversazione di ogni riga, e una riga calcola gli stessi valori chiunque
  altro sia nel passo: una richiesta greedy o con seed dà la stessa risposta da sola e in compagnia (lo controlla
  `tools/many_users.py`). Le richieste che stanno leggendo un prompt si alternano fra i passi di decode: blocchi interi
  quando nessuno genera, pezzi da 256 righe altrimenti, così una generazione non aspetta mai un blocco intero.

### Conversazioni, contesto e code

Un processo tiene molte conversazioni. Una conversazione è la cache di un prefisso di token: le celle KV e l'indice
dei suoi token, lo stato ricorrente alla sua fine, e checkpoint di quello stato lungo il percorso. Una richiesta
continua una conversazione e legge solo ciò che il suo prompt aggiunge.

**Quale conversazione.** Una richiesta fatta con `R tag` (quello che manda il servizio) viene confrontata con ogni
conversazione in memoria e su disco per l'inizio comune più lungo. Continua quella che contiene la parte maggiore del
suo prompt, purché almeno metà del prompt sia lì e ciò che la conversazione contiene oltre la parte comune sia al più
8.192 token, oppure al più quanto la parte comune. Altrimenti parte una conversazione nuova, e quella vecchia resta
intatta per chi ci torna. Dentro la conversazione scelta la richiesta riprende dalla fine quando tutta la
conversazione è nel prompt, altrimenti dall'ultimo checkpoint prima del punto in cui divergono, o dall'inizio quando
non ce n'è. I checkpoint: gli otto più recenti, più uno ogni 131.072 token che resta finché la conversazione contiene
quella posizione.

Una conversazione esegue una richiesta alla volta. Una richiesta il cui prompt comincia con l'intero prompt di una
ancora in corso (un client che ripete la domanda, o manda in anticipo il turno successivo) la aspetta e continua dalla
sua conversazione, se quel prompt è lungo almeno 32.768 token: aprire una seconda conversazione lo rileggerebbe tutto.

**Dove sta una conversazione.**

| | Contiene | Esce quando | Rientra in |
|---|---|---|---|
| VRAM | le celle dei suoi token in una regione del serbatoio; con una lane, anche lo stato ricorrente | a un'altra richiesta serve lo spazio o la lane, la meno usata di recente per prima; mai mentre una richiesta la sta usando, se non per fare a turno | |
| Memoria host (pinned) | lo stesso, copiato mentre si leggeva il prompt | memoria host sopra `BJN_SM75_HOST_GB` (96): la meno usata di recente va su disco | circa 1 ms ogni 1.000 token |
| Disco (`BJN_SM75_SESSION_DIR`) | un file per conversazione, 9,9 kB per token | più vecchia di `BJN_SM75_KEEP_SECONDS` (sette giorni), oppure cartella sopra `BJN_SM75_DISK_GB` (200): si cancellano i file più vecchi | il tempo di leggere il file |

La copia in memoria host avviene mentre si legge il prompt e fra una richiesta e l'altra, quindi lasciare la VRAM dopo
non costa nulla. Una conversazione inattiva da `BJN_SM75_SPILL_SECONDS` (un'ora) va su disco ovunque si trovi. A un
arresto ordinato ogni conversazione viene salvata; un riavvio le ritrova. Senza una cartella delle sessioni nulla viene
salvato, e la memoria host sopra il suo tetto dimentica la conversazione meno usata di recente. Un file appartiene ai
pesi e al layout del motore che l'ha scritto: un altro motore lo ignora. Una conversazione che si perde in un punto
qualsiasi del percorso è solo una cache: la richiesta successiva rilegge il suo prompt dall'inizio.

**Il serbatoio.** Il contesto delle conversazioni in VRAM è un solo serbatoio (`CONTEXT`). Una conversazione ne ha una
regione contigua, grande quanto ciò che contiene più 2.048 token, a segmenti di 16.384. La regione cresce di un
segmento mentre una richiesta genera e si restringe quando finisce. Quando una regione non può crescere dov'è, si
sposta in un varco che la contiene; quando lo spazio libero è a pezzi, le regioni vengono fatte scorrere per unirlo.

**Code.** Una richiesta parte quando ha una lane (girano insieme `BJN_SM75_LANES` richieste) e una regione per il suo
prompt.

1. Si usa per primo lo spazio libero.
2. Poi le regioni delle conversazioni inattive, la meno usata di recente per prima: tornano in memoria host.
3. Se il resto è tenuto da richieste in corso, la richiesta aspetta. Dopo `BJN_SM75_TURN_SECONDS` (10) quelle che sono
   in VRAM da almeno altrettanto la lasciano, per prima quella entrata prima, finché la richiesta entra. Aspettano in
   memoria host, rientrano nello stesso ordine e riprendono da dove erano. Le loro risposte non cambiano
   (`tools/pool_pressure.py`).
4. Una richiesta più grande dell'intero serbatoio viene rifiutata subito.

Lo stesso vale per una richiesta a cui serve un segmento in più mentre genera. Le richieste sono servite nell'ordine
di arrivo, salvo che una che non può ancora partire non trattiene quelle dietro di lei che possono.

Il servizio rifiuta con 429 una richiesta oltre il numero di lane; un gateway davanti tiene la sua coda
([`gateway/`](../gateway)). Ogni riga di `BJN_SM75_LEDGER` dice quanto la richiesta ha aspettato prima di partire
(`queued_ms`), quante volte ha lasciato la VRAM (`suspensions`), quanto del suo prompt era in cache (`reused`) e, per
una conversazione nuova, quanto del suo prompt era già in un'altra (`elsewhere`).

### Protocollo

`bjn-sm75 MATRICES.pack EXPERTS.pack INDEX CONTESTO`, dove `CONTESTO` è il serbatoio condiviso da tutte le
conversazioni (un multiplo di 64, da 16.384 a 2.097.152; una conversazione al massimo 1.048.576). Dopo `READY` legge
le richieste da standard input:

| Richiesta | |
|---|---|
| `[S name\|R tag] SPEC\|GEN limit [settings] id...` | Genera. `S name`: la conversazione indicata dal client. `R tag`: il motore sceglie la conversazione che contiene già la maggior parte del prompt. `SPEC` usa le bozze, `GEN` no. Un prompt può contenere `@file:nx:ny`, le righe del proiettore di un'immagine. |
| `SCORE n id...`, `ROWCOST n id...` | Diagnostiche: probabilità di una continuazione nota; tempo di un passo del tronco per numero di righe. |
| `SESSIONS`, `PARK name`, `SPILL name`, `DROP name`, `CANCEL tag`, `QUIT` | Stato, parcheggio in RAM, salvataggio su disco, rimozione, interruzione di una richiesta, uscita. |

Risposte: `[@tag ]TOKEN id`, `[@tag ]DONE n`, `[@tag ]ERR motivo`. Le impostazioni di campionamento vanno prima degli
ID: `t=` temperatura, `k=` top-k, `p=` top-p, `s=` seed, `r=` presence penalty, `l=` la penalità usata mentre un
reasoning si ripete. Senza impostazioni la scelta è deterministica.

### Impostazioni

Variabili d'ambiente del processo; il servizio le passa con `--engine-env`.

| | |
|---|---|
| `BJN_SM75_LANES` | Generazioni contemporanee (4). |
| `BJN_SM75_PREFIX_ROWS` | Righe di un blocco di prompt (2.048; 256 usa meno VRAM di lavoro). |
| `BJN_SM75_PREFIX_CACHE` | Cache del prefisso fra richieste (accesa). |
| `BJN_SM75_DRAFTS`, `BJN_SM75_DRAFT_MIN` | Bozze per ciclo (2) e sicurezza richiesta per la seconda (0,7). |
| `BJN_SM75_DRAFT_VOCAB`, `BJN_SM75_DRAFT_CONTEXT` | Il file della shortlist del drafter; se propone anche i token della conversazione (acceso). |
| `BJN_SM75_SPEC_SAMPLING` | Campionamento speculativo (acceso). |
| `BJN_SM75_SESSION_DIR`, `BJN_SM75_HOST_GB`, `BJN_SM75_DISK_GB`, `BJN_SM75_SPILL_SECONDS`, `BJN_SM75_KEEP_SECONDS`, `BJN_SM75_SAVE_ON_EXIT` | Conversazioni in memoria host e su disco: vedi sopra. Senza una cartella nulla va su disco. |
| `BJN_SM75_IMAGE_DIR` | Dove stanno le righe del proiettore delle immagini. |
| `BJN_SM75_CHECKPOINTS` | Checkpoint recenti dello stato ricorrente tenuti per conversazione (8), oltre a uno ogni 131.072 token. |
| `BJN_SM75_TURN_SECONDS` | Per quanto una richiesta tiene il suo posto in VRAM mentre un'altra aspetta contesto (10). |

Diagnostiche: `BJN_SM75_LEDGER` (una riga per richiesta: bozze, cicli, tempi), `BJN_SM75_STEP_PARTS` e
`BJN_SM75_PREFIX_PARTS` (tempo di ogni parte di un passo di decode e della lettura del prompt), `BJN_SM75_PHASES`,
`BJN_SM75_SELFTEST` (i kernel principali da soli, contro semplici letture di memoria), `BJN_SM75_DUMP_LOGITS`.

### Sorgenti (`engine/`)

| | |
|---|---|
| `main.cu` | La sessione: pesi, stato, lettura del prompt, passo di decode, ciclo speculativo, ciclo delle richieste. |
| `q8_dot.cuh`, `row_ops.cuh`, `pair.cuh`, `ops.cuh` | Proiezioni intere e kernel di un passo di decode. |
| `tensor_core.cuh`, `prompt_block.cuh`, `prefix_rows.cuh` | Kernel dei blocchi di prompt. |
| `recurrent_block.cuh` | Stato ricorrente. |
| `attention_tile.cuh`, `kv_cache.cuh` | Attenzione, cache KV a 6 bit, selezione dei gruppi. |
| `conversation.hpp`, `conversations.inc` | Conversazioni, lane, parcheggio, disco. |
| `weights.hpp`, `sampler.hpp` | Pack e indice; il campionatore host. |

## `bjn-nc` (NemoChonk Nano 95B-A7B)

`bjn-nc` (`engine-nc/main.cu` e i suoi header) legge direttamente le due parti GGUF di Maya-M senza un passaggio di
conversione offline.

### Modello e architettura

NemoChonk Nano 95B-A7B (quantizzazione Maya-M con pesi Heretic): 40 layer di larghezza 3.072 — 32 blocchi ricorrenti
Gated Delta Product (GDP: 24 teste, chiave 128, valore 64, 3 passi, 16.896 canali di convoluzione) e 8 blocchi di
attenzione sparsa multi-query (DSA: 16 teste di query, 1 testa KV da 256, selezione delle migliori 2.048 celle con un
indexer a 4 teste da 128). Ogni blocco MoE instrada i migliori 10 di 512 esperti IQ3_S (larghezza latente 768, interna
4.096) accanto al percorso condiviso; il tronco è in Q8_0/BF16 e il secondo shard include il drafter MTP. Vocabolario
262.144, contesto fino a 1.048.576.

### Memoria e pesi

All'avvio `bjn-nc` riordina in VRAM gli esperti IQ3_S per blocco (zero memoria extra), converte i pesi BF16 del tronco
in FP16 e divide la testa Q8_0 in due piani da 4 bit (`hi`/`lo`) così il pre-passaggio top-k esatto legge metà byte
(0,71 ms). Gli embedding dei token (~0,8 GiB) restano in RAM.

Con il serbatoio da 2.097.152 celle (pagine da 256 celle; `--pool` accetta fino a 4.194.304):

- **Pesi**: 41,81 GiB in VRAM (esperti, tronco, testa e drafter MTP).
- **Chiavi dell'indexer**: sempre residenti in VRAM per l'intero serbatoio (8 layer DSA × 132 byte per cella = 2,06 GiB
  a 2M di celle), così la selezione sparsa top-2.048 gira a piena velocità GPU.
- **Cache KV ibrida**: K e V a 6 bit con scale FP16 (8 layer DSA × 416 byte per cella). Quando l'intero serbatoio entra
  in VRAM (come a 1M di celle: 4,28 GiB insieme all'indexer), tutte le pagine restano in VRAM. Oltre, `bjn-nc` alloca
  un'arena KV calda in VRAM con la memoria libera residua (lasciando ~640 MiB di margine per i grafi CUDA) e mappa
  l'intero serbatoio in RAM host pinned zero-copy (a 2.097.152 celle su 48 GiB: 631.296 celle / 1,96 GiB in VRAM +
  6,50 GiB in RAM host mappata, con ~0,61 GiB liberi sulla scheda). Le pagine delle conversazioni inattive vengono
  retrocesse LRU in RAM host (tenendo calde più a lungo le prime 4 pagine sink), mentre le conversazioni attive
  riportano in VRAM le pagine sink e quelle più recenti.
- **Spazio di lavoro**: ~330 MiB con 4 lane e 2 bozze, inclusa la KV ad anello da 2.048 celle per lane del drafter MTP
  (~3,3 MiB).

### Come lavora

- **Lettura del prompt.** Blocchi da 1.024 righe eseguono le proiezioni dense sui tensor core FP16 via cuBLAS, gli
  esperti IQ3_S sui tensor core INT8 di Turing (`mma.sync.aligned.m8n8k16`) con ReLU²+Q8 fuso, l'attenzione sparsa su
  tile WMMA FP16 con punteggi dell'indexer sui tensor core e selezione top-2.048 a istogramma, e gli aggiornamenti GDP
  a blocchi su 16 corsie. Mentre un'altra lane sta generando, il prefill si alterna al decode con un budget temporale
  (~0,70× il tempo GPU di un blocco da 512 token) così i prompt concorrenti restano rapidi mentre le generazioni attive
  continuano a rispondere.
- **Decode e MTP.** Fino a 4 lane condividono un passo di decode (fino a 16 righe). Sia il passo di decode (+ pre-pass
  della testa) sia ogni passo del drafter MTP sono catturati come grafi CUDA (`--default-stream=per-thread`). Se
  l'istanziazione di un grafo incontra pressione VRAM, `bjn-nc` svuota i grafi in cache (`cudaDeviceGraphMemTrim`),
  ritenta una volta e passa ai lanci diretti senza errore. Il drafter MTP residente in VRAM propone su una shortlist
  contigua ordinata per frequenza di 131.072 token e concatena fino a `BJN_NC_DRAFTS` (default 2, max 3) bozze quando
  la sicurezza raggiunge `BJN_NC_DRAFT_MIN` (0,65).
- **Visione integrata.** `vision.cuh` carica il proiettore BF16 (`BJN_NC_PROJECTOR`) in memoria host e lo esegue layer
  per layer nello spazio di lavoro dei prompt fra un lancio e l'altro, senza occupare VRAM fissa. I gate FFN e gli
  score di attenzione accumulano in FP32 con scaling dinamico per riga prima della proiezione FP16 di uscita, evitando
  overflow FP16 su screenshot ad alto contrasto.
- **Sessioni e code.** Stesso modello di riuso del prefisso, copia in RAM pinned (segmenti da 64 pagine / 68,5 MiB),
  scaricamento LRU su disco (file `.bjs` in `BJN_NC_SESSION_DIR`), sospensione a turni (`BJN_NC_TURN_SECONDS`) e
  cancellazione di `bjn-sm75`.

### Protocollo e impostazioni

`bjn-nc MODELLO-00001-of-0000N.gguf SERBATOIO` (opzioni di test autonomo: `--ids`, `-n`, `--copies`, `--drafts`,
`--dump`). Dopo `READY bjn-nc context=SERBATOIO`, usa lo stesso protocollo a righe di `bjn-sm75` (`S`/`R`,
`SPEC`/`GEN`, `SESSIONS`, `PARK`, `SPILL`, `DROP`, `CANCEL`, `QUIT`), con due aggiunte: `V chiave nx ny` codifica
un'immagine RGB in `BJN_NC_IMAGE_DIR` in righe del proiettore, e `m=` imposta `min_p`.

| Impostazione | Scopo (default) |
|---|---|
| `BJN_NC_LANES` | Generazioni contemporanee (4). |
| `BJN_NC_DRAFTS`, `BJN_NC_DRAFT_MIN` | Profondità delle bozze (2, max 3) e soglia di concatenazione (0,65). |
| `BJN_NC_KV_VRAM` | Forza il numero di celle KV tenute in VRAM (`0` tiene tutta la KV in RAM host mappata; default: automatico dalla VRAM libera). |
| `BJN_NC_NO_GRAPH` | Disattiva i grafi CUDA (diagnostica). |
| `BJN_NC_PROJECTOR`, `BJN_NC_IMAGE_DIR` | Percorso del GGUF del proiettore BF16; cartella cache delle immagini. |
| `BJN_NC_SESSION_DIR`, `BJN_NC_HOST_GB`, `BJN_NC_DISK_GB`, `BJN_NC_SPILL_SECONDS`, `BJN_NC_KEEP_SECONDS`, `BJN_NC_SAVE_ON_EXIT`, `BJN_NC_SPARE_SEGMENTS` | Copia in RAM host (96 GiB) e persistenza su disco (200 GiB, scarico dopo 1 h, conservazione 7 giorni). |
| `BJN_NC_TURN_SECONDS`, `BJN_NC_LEDGER` | Intervallo dei turni sotto pressione del serbatoio (10 s); registro per richiesta. |

### Sorgenti (`engine-nc/`)

| | |
|---|---|
| `main.cu`, `sessions.inc` | Caricatore (riordino pesi, testa a piani 4 bit), decode e MTP su grafi CUDA, serbatoio a pagine, sessioni RAM/disco, ciclo delle richieste. |
| `kernels.cuh`, `iq3s_grid.cuh`, `common.cuh` | Kernel SM75 (cuBLAS FP16 TC, IQ3_S INT8 TC e decode 4 righe/warp, WMMA FP16 MQA sparsa, GDP a blocchi, testa 4 bit). |
| `vision.cuh` | Torre visiva BF16 a pezzi nello spazio di lavoro dei prompt. |
| `gguf.hpp`, `sampler.hpp`, `sampler_test.cpp` | Lettore GGUF multi-parte; campionatore host (`min_p`, `propose`/`verify` speculativi, guardia anti-loop) e test unitari. |

## Strumenti

`tools/qualify.sh` qualifica `bjn-sm75`; `tools/nc_qualify.py` qualifica `bjn-nc` e il profilo di servizio NemoChonk
(protocollo del motore, sessioni, pressione del serbatoio, KV ibrida VRAM/RAM, servizio HTTP e riconoscimento immagini).
I singoli strumenti:

| | |
|---|---|
| `nc_qualify.py` | Qualifica end-to-end di `bjn-nc` e `--model nemochonk`. |
| `seed_history.py`, `seed_repeat.py` | Una richiesta con seed contro la storia della sessione e contro la cache. |
| `mtp_compare.py` | Accettazione delle bozze e decode sui prompt canonici; anche il confronto dei token in greedy fra due build. |
| `sampling_check.py`, `spec_sampling_check.py` | Il campionatore contro i logit; il ciclo speculativo contro il campionamento semplice. |
| `api_check.py` | Il servizio end-to-end. |
| `stress.py`, `sessions.py`, `scale.py` | Carico misto con cancellazioni e guasti, parcheggio e disco, due conversazioni da 600k token. |
| `pool_pressure.py` | Un serbatoio più piccolo di ciò che tengono le richieste in corso: turni in VRAM, regioni che crescono, due richieste con lo stesso prompt. |
| `many_users.py` | Più conversazioni che generano insieme: velocità per numero, e ogni risposta contro la stessa conversazione da sola. |
| `turns_replay.py`, `prefill_parts.py`, `loop_diag.py` | Banchi su una sessione agentica registrata (un file privato di ID di token, non nel repository). |
| `score.py` | Probabilità di una continuazione nota, token per token, per due build: il controllo per una modifica che non deve conservare i token. |
| `row_cost.py` | Tempo di un passo del tronco con una–quattro righe di una conversazione, e peso di ogni parte. |
