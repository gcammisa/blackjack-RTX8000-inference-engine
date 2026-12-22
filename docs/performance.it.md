# Prestazioni

*[English](performance.md)*

Dove va il tempo, cosa è entrato e cosa è stato scartato, perché chi riprende il lavoro non ripeta prove già chiuse.
Tutto su una Quadro RTX 8000 a scheda libera, stesso binario con una modifica spenta e accesa, bracci alternati. Una
modifica entra se supera un criterio fissato prima della misura; altrimenti si toglie dal sorgente.

Due cose da sapere prima di misurare: una scheda sotto carico prolungato arriva a 86–87 °C e perde il 3–5%, e lo
stesso riferimento deriva di qualche punto durante una serie. Un numero vale solo contro un riferimento misurato
accanto.

## Qwen4 (`bjn-sm75`): il limite — la banda di memoria

Una lettura semplice dalla VRAM va a 590–658 GB/s (672 nominali). Per ogni token e ogni riga gli esperti leggono
826 MB (8 esperti × 40 layer a 6,56 bit per peso); le matrici dense, condivise fra le righe, circa 2,0 GB. Un ciclo a
due righe legge circa 3,7 GB: a 620 GB/s sono 6,0 ms su 10,3 misurati. **Il 58% del ciclo di decode è banda di
memoria**; il resto è latenza di circa 1.100 kernel piccoli.

I kernel grossi sono già vicini al tetto: gate+up degli esperti 490 GB/s, proiezione dello stato ricorrente 597,
testa 650.

## Passo di decode

Un passo del tronco a due righe dura 10,59 ms. Tempo risparmiato togliendo una parte:

| Parte | ms | di cui |
|---|---:|---|
| Esperti | 4,15 | gate+up 1,90, down 1,35, instradamento 0,38, condiviso 0,14 |
| Stato ricorrente | 2,70 | proiezione 1,50, aggiornamento 0,87, uscita 0,61, convoluzione 0,18 |
| Attenzione | 2,21 | lettura KV 1,44, proiezioni q/k/v 0,62, uscita 0,36, righe 0,32 |
| Hyper-connection | 1,64 | down 0,94, coda 0,82, ingresso 0,29 |
| N-gram | 0,37 | |

Righe di verifica (una per bozza): una riga 8,7 ms, la seconda +1,7, la terza +2,2, la quarta +4,1. Ogni riga sceglie
i suoi 8 esperti per layer, quasi tutti diversi da quelli delle altre, quindi i byte letti crescono con le righe:
almeno 1,33 ms per riga anche con kernel perfetti. Una bozza costa circa 0,5 ms per ciclo. Il campionamento porta la
testa da 0,5 a 1,7 ms.

**Entrato**

| | Guadagno |
|---|---|
| Una seconda bozza solo quando il drafter è sicuro almeno a 0,7 | +1–2% |
| Il drafter propone anche i token già visti nella conversazione | token per ciclo +4,0%, decode +2,6% sui turni agentici reali; pari su testo nuovo |
| La proiezione d'ingresso del drafter legge i pesi una volta per i quattro stream | bozza 0,99 → 0,87 ms |
| Testa esatta a top-k e campionamento speculativo per rigetto | decode campionato +11–18% |
| `CUDA_MODULE_LOADING=EAGER`, forzato dal motore | toglie una modalità lenta (~6%) in cui partiva circa metà dei processi |
| Profilo del driver che tiene la scheda in P0 ([install.it.md](install.it.md)) | +3–4% |

**Scartato**

| | Esito |
|---|---|
| Una terza bozza per ciclo | perde: la terza riga costa quanto potrebbe rendere |
| Due bozze senza la soglia di sicurezza | pari |
| Gate+up degli esperti con 4 o 8 blocchi caricati insieme | pari / −3%: il kernel è limitato dalla banda, non dalle attese |
| Down degli esperti con 2 blocchi insieme; down che quantizza da sé il proprio ingresso | pari / −15% |
| q/k/v in un solo lancio; stato ricorrente fuso; esperti fusi con l'ingresso dell'hyper-connection successiva | pari: un lancio costa 1,7 µs. Insieme tolgono il 2–3% al passo isolato e nulla al decode reale |
| Una riga di pesi degli esperti su 8, 16 o 32 thread invece di un warp | gate+up peggiora, down pari |
| Una shortlist del drafter da 65.536 token | stesso guadagno dei token della conversazione, con una testa doppia da leggere |
| Grafi CUDA che rieseguono i segmenti del tronco | più lenti, misurati tre volte (da −1% a −3%) |

Fuori per regola: esperti a meno di 6 bit (−31% dei loro byte, circa l'8% del ciclo), perché cambierebbe il modello.

## Più richieste insieme

Le richieste che stanno generando condividono il passo di decode, quindi i pesi densi si leggono una volta per tutte.
Quattro conversazioni da 20.000 token, 400 token ciascuna, metà greedy e metà campionate con seed, scheda a 76–79 °C:

| Generano insieme | In tutto | Ciascuna |
|---|---:|---:|
| 1 | 190–208 tok/s | |
| 2 | 237–245 | 115–126 |
| 3 | 256–263 | 78–91 |
| 4 | 262–281 | 62–72 |
| 8 (otto lane) | 273 | 33–34 |

A turni, come prima, il totale restava l'1–3% sotto una richiesta da sola. Ora quattro insieme emettono 1,3–1,45 volte
tanto; oltre quattro il totale non cresce, ogni richiesta diventa solo più lenta. Ogni risposta è uguale a quella della
stessa conversazione da sola.

Un passo di 3, 6, 9 e 12 righe passa 8,0, 13,8, 18,2 e 22,4 ms negli esperti (parti cronometrate una a una): circa
1,6 ms per riga su 2,7, vicino agli 1,33 ms che costano i soli byte. Per questo il totale smette di crescere.

**Contesto.** Il serbatoio tiene 1.605.632 token da quando la cache KV è passata da 8 a 6 bit per valore (9.856 byte
per token invece di 12.672). Stessa velocità: ciclo di decode 10,5–10,8 ms contro 11,0, lettura a freddo di 20.000
token 9,27 s in entrambi. Qualità, come media di −log p del token vero successivo su 2.000 token dopo 6.000, 40.000 e
150.000 di contesto: −0,004, +0,007 e +0,004 rispetto a 8 bit, con errori standard di 0,006, 0,003 e 0,004; il token
più probabile è lo stesso nel 96–98% delle posizioni.

**Prompt letti insieme.** Più prompt letti nello stesso momento impiegano quanto uno dopo l'altro: tre letture a
freddo da 60.000 token, 1.994 tok/s in tutto contro 2.046 di una sola, e 2.024 in un serbatoio che ne tiene due su tre,
dove fanno a turno in VRAM. Un blocco di prompt viene tagliato in pezzi da 256 righe solo mentre una richiesta sta
generando, che non deve aspettare un blocco intero. Tagliando ogni volta che giravano due richieste, come prima, si
leggevano 1.640–1.680 tok/s in tutto: con 256 righe i pesi di un esperto si leggono per meno token alla volta. Un
prompt letto mentre un'altra richiesta genera va a circa 1.300 tok/s, e la generazione a circa 85.

Scartato: meno bozze per richiesta quando generano in più (una bozza 254 tok/s in quattro contro 271, nessuna 216).
Una bozza vale ancora la sua riga, e ciò che estrae una richiesta con seed dipenderebbe da chi altro sta generando.

## Lettura del prompt

Il carico reale non è un prompt freddo. In una sessione agentica un turno legge una mediana di circa 1.200 token nuovi
(10° percentile 241, 90° 3.829) a 40–160k di contesto; il resto viene dalla cache del prefisso. Il 70% dei token letti
sta in turni da più di 2.048 token.

Tempo di device dei blocchi su 25 turni reali, prima degli ultimi kernel: esperti 28% (gate+up 13%, down 8%), stato
ricorrente 28% (aggiornamento 12%, proiezione 9%), attenzione 26% (celle KV 15%, selezione dei gruppi 5%),
hyper-connection 11%, n-gram 4%, semina del drafter 2%. Per turno: 57 ms fissi più 569 µs per token letto.

**Entrato** (tutto con token o logit identici)

| | Guadagno |
|---|---|
| Proiezioni dense Q8 sui tensor core, 128 righe di pesi × 64 token per blocco; route degli esperti raggruppate su 16 blocchi; letture dei valori dell'attenzione emesse a otto celle per volta | insieme +9–11% |
| Aggiornamento ricorrente con otto thread per colonna (3,9 → 1,94 ms per blocco); down degli esperti con 128 righe di pesi per blocco | insieme +6–9% |
| Ingresso del drafter da un'immagine Q8, stessa aritmetica a blocco e nel passo di bozza | +5% turni reali, +7% a freddo |
| Le otto teste di un gruppo KV affiancate in memoria condivisa | +1,3% |
| Proiezioni dense con 128 × 128 per blocco | +1,6% turni reali, +3,4% a freddo |

**Scartato**

| | Esito |
|---|---|
| Letture anticipate delle chiavi nell'attenzione | lettura KV più lenta del 26% |
| Pesi di un chunk caricati prima dello staging nei kernel tensor core | invariato |
| Run degli esperti da 64 token | nessun guadagno chiaro |
| Letture dei valori a gruppi di 16 o 32 celle invece di 8 | lettura KV più lenta |
| Punteggi dei gruppi con 16 righe per blocco invece di 8 | nessun guadagno |
| Lo schema a 128 righe su gate+up degli esperti | più lento (2,5 → 2,7 ms) |
| Aggiornamento ricorrente con 64 colonne per blocco | trascurabile |

## Cosa resta aperto

- **Decode.** Limitato dalla banda e da quante bozze vengono accettate. Guadagna ciò che fa emettere più token per ciclo.
- **Un kernel persistente per il ciclo di decode: mai costruito.** Un ciclo emette circa 1.080 lanci. Una prova
  isolata su 2.000 fasi vuote ha misurato 1,6–2,0 µs per un lancio e 0,75–1,75 µs per una barriera dentro un unico
  kernel di lunga durata: al più circa 1 µs risparmiato per confine, quindi circa 1 ms su un ciclo di 12,5 ms (~8%) se
  l'intero ciclo fosse riscritto come un solo kernel. È un tetto, non una misura. Il guadagno reale è probabilmente più
  basso: fondere i kernel piccoli in sette modi diversi, che toglie anch'esso lanci e attese, non ha dato nulla sul
  decode reale, e il 58% del ciclo è banda che un kernel persistente non tocca. È una riscrittura grossa, che deve
  conservare token identici e seed stabili. Un primo passo meno costoso sarebbe misurare quanta parte di un ciclo
  reale è latenza dei lanci, cronometrando il ciclo con i kernel piccoli di un blocco sostituiti da un solo kernel con
  barriere.
- **Più richieste.** Il costo che resta sono gli esperti di ogni riga (1,6 ms per riga). Righe di richieste diverse
  scelgono di rado lo stesso esperto, quindi lì non c'è altro da condividere.
- **Una conversazione nuova che comincia come un'altra.** Oggi legge tutto il suo prompt, anche quando un'altra
  conversazione ha lo stesso inizio (un agente e i suoi sub-agenti con lo stesso prompt di sistema e gli stessi
  strumenti). Le celle della parte comune si potrebbero copiare e lo stato ricorrente prendere da un checkpoint
  dell'altra conversazione. Si può riusare solo un inizio comune: lo stesso testo più avanti in un prompt diverso no,
  ogni cella dipende da tutto ciò che la precede. Il registro delle richieste dice quanto spesso succede
  (`elsewhere=`: token del prompt di una conversazione nuova che un'altra ha già).
- **Turni brevi a contesto lungo.** Restano: gate+up degli esperti 13%, lettura delle celle KV 15% (limitata dai byte
  letti), proiezione dello stato ricorrente 9%, selezione dei gruppi 5%.

## Lezioni sulla correttezza

- **Seed e lettura del prompt.** Una prima versione quantizzava l'ingresso del drafter solo nella lettura a blocco: la
  stessa richiesta con seed dava risposte diverse letta a freddo e ripresa dalla cache. Ogni riga deve lasciare al
  drafter gli stessi valori comunque sia stata letta.
- **Bozze e stato lasciato dal turno.** Una bozza che coincide con il token di fine turno non va tenuta come riga,
  altrimenti lo stato lasciato dal turno dipende dal drafter e il turno successivo riparte da una posizione diversa. I
  token della conversazione dati al drafter si ricostruiscono dal prompt a ogni ripresa, non da ciò che la sessione ha
  generato.
- **Ordine delle somme.** Cambiare l'ordine delle somme FP32 nella verifica sposta l'accettazione delle bozze di vari
  punti: preferire riscritture che conservano le somme, e confrontare il tempo per ciclo oltre ai token al secondo.

## NemoChonk (`bjn-nc`)

Misurato su una Quadro RTX 8000 libera con pesi Maya-M IQ3_S Heretic, serbatoio KV da 1.048.576 celle e drafter MTP
residente tutti in VRAM (41,81 GiB pesi + 4,28 GiB KV/indexer + spazio di lavoro).

**Pavimento di banda.** Un token legge circa 5,2 GB dalla VRAM (tronco ~3,6 GB, testa di uscita 0,85 GB, 10 esperti
IQ3_S attivi ~0,76 GB), per un pavimento fisico GDDR6 di ~8,2 ms. Il decode a una riga dura 11,4 ms/tok (85,8–87,8
tok/s senza MTP). A differenza di Qwen4 qui domina il tronco denso rispetto agli esperti, quindi sia il passo di decode
condiviso sia il drafter MTP residente in VRAM rendono molto.

| Carico | Velocità |
|---|---:|
| Lettura del prompt, 3,4k token a freddo (blocchi da 1.024 righe) | 1.769 tok/s |
| Decode, 1 richiesta senza MTP | 85,8–87,8 tok/s |
| Decode, 1 richiesta con MTP (`BJN_NC_DRAFT_MIN=0.65`, prosa a 3,4k ctx) | 113,5 tok/s |
| Decode, 1 richiesta con MTP (codice, serbatoio 1M) | 125–130 tok/s |
| Decode, 4 richieste che generano insieme (`d=1` / `d=0`) | 262,1 (65,5 ciascuna) / 247,7 tok/s |

**Cosa è entrato**

- **Layout e kernel IQ3_S.** Il riordino degli esperti per blocco `[B, n]` al caricamento (zero VRAM extra) abilita il
  decode contiguo a 4 righe/warp (+50% su dati reali) e i blocchi prompt su tensor core INT8
  (`mma.sync.aligned.m8n8k16`, tabella condivisa da 512 elementi senza conflitti di banco, segno branchless, ReLU²+Q8
  fuso).
- **Tronco denso e attenzione sparsa.** Pesi BF16 del tronco convertiti in FP16 al caricamento ed eseguiti su tensor
  core via cuBLAS; MQA sparsa (`TOPK=2.048`) su tile WMMA FP16 da 64 celle; ricorrenza GDP a blocchi.
- **Testa esatta a due piani 4 bit.** Dividere `output.weight` Q8_0 in due piani `hi`/`lo` da 4 bit dimezza i byte
  letti dal pre-passaggio top-k (0,71 ms, zero VRAM extra).
- **Grafi CUDA.** Catturare sia il passo di decode (+ pre-pass della testa) sia ogni passo MTP con
  `--default-stream=per-thread` elimina l'overhead di lancio (a differenza di `bjn-sm75`, dove i grafi a segmenti
  erano più lenti).
- **Drafter MTP residente.** Tenere il drafter in VRAM con una KV ad anello da 2.048 celle per lane (3,3 MiB) e una
  shortlist contigua di 131.072 token evita di spostare esperti in RAM e concatena le bozze sopra sicurezza 0,65.
- **DSA a contesto lungo, prefill/decode misto e fallback dei grafi.** Punteggi dell'indexer sui tensor core con
  selezione top-2.048 a istogramma, attenzione prefill con softmax online, GDP a blocchi su 16 corsie, riduzioni in
  shared memory nel decode multiutente e alternanza prefill/decode a budget temporale (~0,70× il tempo GPU di un blocco
  da 512 token, ribilanciata dal precedente 1,5×/256 per circa raddoppiare la lettura parallela mantenendo fluida la
  generazione concorrente). In caso di OOM nell'allocazione dei grafi CUDA, i grafi in cache vengono svuotati con fallback ai lanci
  diretti.
- **Serbatoio KV ibrido da 2M.** Tenere in VRAM tutte le chiavi 8 bit dell'indexer DSA (2,06 GiB a 2.097.152 celle)
  dividendo i payload K/V a 6 bit fra un'arena calda in VRAM (631.296 celle / 1,96 GiB) e RAM host mappata zero-copy
  (6,50 GiB) raddoppia il serbatoio residente su 48 GiB senza ridurre pesi o MTP e lascia ~0,61 GiB liberi per i grafi
  CUDA. Le conversazioni attive tengono in VRAM i sink dell'attenzione e le pagine recenti; le pagine inattive vengono
  retrocesse LRU in RAM host.

**Correttezza.** Il decode greedy coincide con il riferimento oltre il taglio DSA da 2.048 token (KL ≤ 0,005);
`drafts=0` e `drafts=3` emettono token identici bit-a-bit su 128 token di prosa e codice; quattro richieste parallele
coincidono con le esecuzioni singole; i percorsi con KV in RAM host e promozione/retrocessione sono identici bit-a-bit
a tutta VRAM (`tools/nc_qualify.py`).
