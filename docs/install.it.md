# Installare e compilare Blackjack

*[English](install.md)*

I comandi si lanciano dalla radice del checkout. Ciò che viene scaricato o compilato va in `.build/` e `third_party/`,
che Git ignora.

Finito questo, per *usare* il servizio — avvio, arresto, prova di funzionamento, aggiornamento, rollback — vedi
[usage.it.md](usage.it.md).

## Requisiti

| | |
|---|---|
| GPU | Quadro RTX 8000, 48 GB (Turing). I motori sono compilati solo per `sm_75` e dimensionati per 48 GB; con il servizio attivo non ci devono essere altri processi sulla scheda. |
| Driver e CUDA | Un driver NVIDIA recente e il toolkit CUDA con `nvcc` e cuBLAS (provato: driver 580, CUDA 13.1). |
| CPU | x86-64 con AVX2 (i motori sono compilati con `-march=haswell`). |
| RAM | Qwen4: 55 GB liberi all'avvio (la tabella n-gram da 21,8 GB sta in RAM). NemoChonk: embedding (~0,8 GB), serbatoio KV mappato in host RAM (~6,5 GB con un serbatoio da 2M) e cache delle sessioni in host RAM (fino a 96 GB di default quando attiva). |
| Disco | Qwen4: ~105 GB per i GGUF e i pack. NemoChonk: ~46 GB per le due parti GGUF e il proiettore BF16. Il servizio vuole anche 50 GB liberi all'avvio. |
| Software | Linux con systemd, cmake ≥ 3.24, ninja, g++ con C++17, Python 3.12 o 3.13 con `venv`, git, curl. |

Se `nvcc` non è in `/usr/local/cuda/bin`, indicane il percorso: `-DCMAKE_CUDA_COMPILER=…` per i motori,
`CUDACXX=…` per l'encoder delle immagini.

## Ambiente Python

```sh
git clone REPOSITORY-URL blackjack && cd blackjack
python3 scripts/setup                              # .build/venv con i pacchetti fissati
.build/venv/bin/python service/chat_assets.py      # template di chat e tokenizer ufficiali, fissati per hash
.build/venv/bin/python -m unittest discover -s service/tests      # test del servizio, senza GPU
```

`scripts/setup` crea un venv privato sotto `.build/` da `service/requirements.txt` (Python 3.12 o 3.13). Il gateway ha
il suo ambiente: `gateway/scripts/setup`.

## Qwen4 (`bjn-sm75`)

### File del modello

```sh
scripts/fetch-model
```

Scarica (~53 GB, con ripresa) e verifica i tre file di
`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, tier `UD-Q6_K_XL`, revisione
`adc42b50ad912f36717a5c8836bd1922a18caac7`:

| File | Byte | SHA-256 |
|---|---:|---|
| `…-UD-Q6_K_XL-00001-of-00002.gguf` | 30.450.999.392 | `220d5281bcbc33e5efdd568163f38e7e36bae3bbd2cc59803ddc5b35bdef3f66` |
| `…-UD-Q6_K_XL-00002-of-00002.gguf` (tabella n-gram) | 21.760.487.616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `mmproj-BF16.gguf` (proiettore immagini) | 902.822.144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

Un altro GGUF funziona solo con la stessa architettura e gli stessi tipi di tensore: 912 tensori con gli stessi nomi
e forme, esperti in Q5_K o Q6_K, testa Q8_0. `convert/gguf_header.py FILE.gguf` stampa nomi, forme e tipi dalla sola
intestazione, per confrontarli prima di convertire.

### I pack

```sh
scripts/convert-model
```

Il motore non legge GGUF. Legge due pack e un indice (vedi [engine.it.md](engine.it.md)). La conversione non
riquantizza: riordina i byte quantizzati e controlla per hash ogni tensore scritto rispetto al GGUF. Solo CPU, circa
cinque minuti per pack. Con i file qui sopra il risultato è:

| File | SHA-256 |
|---|---|
| `.build/packs/matrix/manifest.json` | `8875f8ab22d4fd99dd4fd9c7da4017c62f7a2b856e2a64d81680e6f6892b754c` |
| `.build/packs/experts/manifest.json` | `b7cb2e47de8966a4d75746220545f67c52bc97e28d430a1321a86104aa625450` |
| `.build/packs/q6xl.index` | `3a9d699bcf1b4a164aea6e32aa272aac90818b60719012b100bf30c6908193d5` |

Tieni i GGUF: il servizio legge i metadati della prima parte per l'encoder delle immagini.

**Altri percorsi.** Questi sono i default di `service/site_config.py`. Per tenere modelli o pack altrove, scrivi
`.build/site.json` con le chiavi da cambiare, per esempio
`{"matrix_dir": "/data/packs/matrix", "expert_dir": "/data/packs/experts", "index": "/data/packs/q6xl.index"}`.
`python3 service/site_config.py CHIAVE` stampa il percorso in uso.

### Motore ed encoder delle immagini

```sh
cmake -S engine -B .build/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build .build/build --parallel 2
scripts/build-vision-encoder
```

`bjn-sm75` è un solo file sorgente con i suoi header, contro il toolkit CUDA e cuBLAS. `scripts/build-vision-encoder`
scarica llama.cpp a un commit fissato in `third_party/` e crea `bjn-vision-encode` in `.build/vision-encoder/`: un
piccolo processo sulla libreria `mtmd` di llama.cpp che trasforma un'immagine in righe del proiettore. Il motore non
dipende da lui; il servizio sì, e il rilascio ne fissa l'hash.

Per provare il motore a mano, a scheda libera:

```sh
site() { python3 service/site_config.py "$1"; }
BJN_SM75_DRAFT_VOCAB=$(site draft_vocab) \
  .build/build/bjn-sm75 $(site matrix_pack) $(site expert_pack) $(site index) 65536
# dopo "READY":   SPEC 32 248045 8678 198     →  righe "TOKEN id", poi "DONE n";   QUIT per uscire
```

Il primo avvio impiega circa 90 s perché i pack entrano nella cache del disco; i successivi circa 10 s.

### Facoltativo: profilo P0 del driver

Con carico CUDA il driver tiene la scheda in stato di potenza P2 (frequenza di memoria ridotta), costando il 3–4%. Un
profilo del driver la tiene in P0 per il processo del motore. File `~/.nv/nvidia-application-profiles-rc.d/bjn-sm75`
dell'utente che lancia il servizio:

```json
{
  "rules": [{"pattern": {"feature": "procname", "matches": "bjn-sm75"}, "profile": "bjn-sm75-p0"}],
  "profiles": [{"name": "bjn-sm75-p0", "settings": [{"key": "0x166c5e", "value": 0}]}]
}
```

All'encoder delle immagini serve lo stesso file con il nome `bjn-vision-encode`, altrimenti la scheda resta in P2
mentre gira. Il driver cerca i profili in `$HOME/.nv`: un'unità systemd deve impostare `HOME`
(`Environment=HOME=/root` per un servizio di root). Verifica sotto carico con
`nvidia-smi --query-gpu=pstate,clocks.mem --format=csv`: `P0` e la frequenza piena della memoria.

## NemoChonk (`bjn-nc`)

NemoChonk non ha bisogno di conversione: `bjn-nc` legge direttamente le parti GGUF Maya-M. Servono tre ingressi:

- lo GGUF in due parti **Maya-M-Heretic** nel percorso `nc_model` (prima parte) — vedi sotto;
- il `tekken.json` v15 in `nc_assets` (dalla release Mistral di NemoChonk);
- il [proiettore BF16 di Maya](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) in
  `nc_projector`.

I nomi dei file sono i default di `service/site_config.py`; cambiali in `.build/site.json`.

### Costruire le parti Maya-M-Heretic

I pesi serviti sono la quantizzazione **Maya-M** di Project Maya (esperti IQ3_S, tronco Q8_0, MTP incluso) con i
tensori modificati di [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic)
trapiantati sopra. Heretic modifica 73 tensori — 53 scrittori del residuo nei blocchi 11–31 e 20 `qscale_weight` — e
usa tutto il resto di Maya-M. Il trapianto lo fa `tools/heretic_graft.py`:

```sh
scripts/build-vision-encoder --fetch-only       # scarica llama.cpp (con il modulo gguf)
export PYTHONPATH=$PWD/third_party/llama.cpp/gguf-py

# Parti Maya-M da peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF, parti Heretic da
# synthetic0x/NemoChonk-Nano-95B-A7B-Heretic (revisione 10de1c68); passa entrambe le parti Heretic.
python3 tools/heretic_graft.py MAYA-00001-of-00002.gguf \
  HERETIC-00001-of-0000N.gguf HERETIC-00002-of-0000N.gguf \
  .build/models/nemochonk/Maya-M-Heretic/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf --check
```

`--check` stampa quali tensori cambierebbero senza scrivere. Senza, lo script scrive la prima parte nel percorso di
uscita; copia accanto la seconda parte Maya-M con il nome `-00002-of-00002.gguf` corrispondente. Poi entrambe le parti
vanno in `nc_model`:

```sh
.build/models/nemochonk/Maya-M-Heretic/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf
.build/models/nemochonk/Maya-M-Heretic/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00002-of-00002.gguf
```

`scripts/release-nc` trova la seconda parte dalla prima e fissa per SHA-256 entrambe. Un tensore la cui forma o tipo lo
script non sa riprodurre viene segnalato come saltato; i 73 tensori modificati sono tutti matrici Q8_0 o scale F32 e
vengono gestiti. Verifica con `convert/gguf_header.py`: la parte fusa deve avere gli stessi nomi, forme e tipi di
Maya-M. Il risultato si comporta come Maya-M tranne dove Heretic l'ha cambiato: il tasso di rifiuti scende a zero sul
set di prova mentre i prompt non correlati restano equivalenti.

### Build e rilascio

```sh
cmake -S engine-nc -B .build/build-nc -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build .build/build-nc
scripts/release-nc .build/build-nc
```

`scripts/release-nc` esegue `engine-nc/sampler_test.cpp`, copia `bjn-nc` in `.build/release-nc/` (tenendo
`bjn-nc.previous` e `release.previous.json`) e fissa per SHA-256 il motore, le due parti GGUF e il proiettore.
L'encoder integrato non ha bisogno di un processo separato. Immagini e sessioni usano `.build/api/images-nc` e
`.build/api/sessions-nc`. Aggiungi il profilo P0 facoltativo del driver sotto il nome `bjn-nc`.

Qualifica e avvio del servizio sono in [usage.it.md](usage.it.md#nemochonk).

## Gateway

Il gateway è a parte: vedi [gateway/README.it.md](../gateway/README.it.md). Gli servono un venv tutto suo
(`gateway/scripts/setup`), un file di configurazione (`gateway/gateway.example.toml` copiato in
`gateway/data/gateway.toml`) e il provider OpenID dell'organizzazione.

## Dal sorgente, al minimo (senza servizio)

Tutto ciò che fa il servizio, il motore lo fa anche da solo su stdin. La prova end-to-end più piccola a scheda libera:

1. compila `bjn-sm75` (o `bjn-nc`) come sopra;
2. daglielo un prompt breve come ID di token nel protocollo a righe (`SPEC`/`GEN ...`) e leggi le righe `TOKEN`/`DONE`;
3. per il servizio, prosegui con [usage.it.md](usage.it.md).

## Test

Senza GPU:

```sh
.build/venv/bin/python -m unittest discover -s service/tests
(cd gateway && scripts/test)
```

Con GPU: `tools/qualify.sh` per `bjn-sm75`, `tools/nc_qualify.py` per `bjn-nc` (dettagli in
[usage.it.md](usage.it.md)).
