# Blackjack

*[English](README.md)*

Blackjack esegue **Qwen4-35B-A3B** o **NemoChonk Nano 95B-A7B** su una singola Quadro RTX 8000 (Turing, 48 GB).
Insieme al motore ci sono un servizio compatibile con le API OpenAI e un gateway facoltativo che dà a ogni membro di
un'organizzazione una chiave API personale.

Sulla scheda gira un motore CUDA alla volta. [`bjn-sm75`](engine/) legge i pack Q6 nativi per Qwen4. [`bjn-nc`](engine-nc/)
legge direttamente i GGUF Maya-M di NemoChonk, con un drafter MTP e la torre visiva integrata. Entrambi accettano testo
e immagini. Gli amministratori possono [cambiare modello](gateway/README.it.md#cambiare-modello) e vedere l'attività
recente e l'uso per modello.

## Numeri

Misurati su una Quadro RTX 8000 senza altri processi sulla scheda.

**Qwen4-35B-A3B (`bjn-sm75`, UD-Q6_K_XL)**

| | |
|---|---:|
| Decode, turni di una sessione agentica reale a 40–62k token di contesto | 176 tok/s |
| Decode, prompt reale da 158k token, campionamento di default | 159–161 tok/s |
| Lettura del prompt, 40.000 token a freddo | 2.116 tok/s |
| Lettura del prompt, turni reali a 40–62k di contesto | 1.758–1.864 tok/s |
| Lettura del prompt, turni reali a 150k di contesto | 1.515 tok/s |
| Decode, quattro richieste che generano insieme | 262–281 tok/s in tutto |
| Lettura del prompt, tre prompt da 60.000 token a freddo insieme | 1.994 tok/s in tutto |
| Contesto | fino a 1.048.576 token per conversazione, 1.605.632 fra quelle in VRAM |

**NemoChonk Nano 95B-A7B (`bjn-nc`, Maya-M IQ3_S Heretic, serbatoio ibrido 2M + MTP in VRAM)**

| | |
|---|---:|
| Decode, 1 richiesta con MTP (prosa a 3,4k di contesto / codice, serbatoio 1M in VRAM) | 113,5 / 125–130 tok/s |
| Decode, 1 richiesta senza MTP | 86–88 tok/s |
| Lettura del prompt, 3,4k token a freddo | 1.769 tok/s |
| Decode, quattro richieste che generano insieme | 262 tok/s in tutto (65,5 ciascuna) |
| Contesto | fino a 1.048.576 token per conversazione, 2.097.152 nel serbatoio ibrido VRAM/RAM |

Decode: token emessi al secondo dopo il primo. Lettura del prompt: token letti diviso il tempo al primo token. Una
scheda che lavora da un po' si scalda e perde il 3–5%.

## Struttura del repository

| | |
|---|---|
| [`engine/`](engine) | Motore Qwen4 (`bjn-sm75`): `main.cu`, kernel SM75, campionatore lato host. |
| [`engine-nc/`](engine-nc) | Motore NemoChonk (`bjn-nc`): `main.cu`, kernel SM75, grafi CUDA, torre visiva BF16 integrata, sessioni, campionatore host. |
| [`convert/`](convert) | Da GGUF ai pack nativi per `bjn-sm75`. Niente viene riquantizzato. |
| [`service/`](service) | API compatibile OpenAI (Chat Completions, Responses, Completions), template di chat, tokenizer, percorsi dell'installazione. |
| [`vision_encoder/`](vision_encoder) | Encoder delle immagini per Qwen4, costruito su `mtmd` di llama.cpp. `bjn-nc` codifica le immagini nel processo. |
| [`gateway/`](gateway) | Gateway per i soci: login OpenID Connect, chiavi API personali, limiti, uso, cambio modello, pausa della GPU. Facoltativo. |
| [`scripts/`](scripts) | Setup, download del modello, conversione, build, rilascio, avvio e arresto. |
| [`tools/`](tools) | Strumenti di qualifica e misura per entrambi i motori. |
| [`docs/`](docs) | Guide a installazione, API, motori e prestazioni, in inglese e in italiano. |

## Per cominciare

**Qwen4**

```sh
python3 scripts/setup                    # ambiente Python in .build/venv
scripts/fetch-model                      # ~53 GB, verificati per SHA-256
scripts/convert-model                    # pack in .build/packs
cmake -S engine -B .build/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build .build/build
scripts/build-vision-encoder
tools/qualify.sh .build/build/bjn-sm75 first     # GPU libera, ~30 minuti
scripts/release .build/build
scripts/start                            # http://127.0.0.1:8094/v1
```

**NemoChonk** (costruisci le parti GGUF Maya-M-Heretic con `tools/heretic_graft.py`, aggiungi il `tekken.json` v15 e
il proiettore BF16; vedi [docs/install.it.md](docs/install.it.md#nemochonk-bjn-nc))

```sh
python3 scripts/setup
cmake -S engine-nc -B .build/build-nc -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build .build/build-nc
scripts/release-nc .build/build-nc
scripts/serve --model nemochonk --pool 2097152 --ctx 520000 --lanes 4
```

La procedura completa, con requisiti e opzioni, è in [docs/install.it.md](docs/install.it.md).

## Documentazione

- [docs/](docs) — indice delle guide
- [docs/install.it.md](docs/install.it.md) — requisiti, build, preparazione del modello, avvio del servizio
- [docs/usage.it.md](docs/usage.it.md) — avviare e provare il servizio, chiamare l'API, test, aggiornamenti, rollback
- [docs/api.it.md](docs/api.it.md) — cosa supporta l'API: thinking, campionamento, immagini, tool
- [docs/engine.it.md](docs/engine.it.md) — entrambi i motori, formati, memoria, impostazioni
- [docs/performance.it.md](docs/performance.it.md) — dove va il tempo, misure e cosa è stato provato
- [gateway/README.it.md](gateway/README.it.md) — il gateway per i soci

## Qualifica

- **Senza perdita.** Un'ottimizzazione entra solo se in greedy il motore emette gli stessi token e con il campionamento
  conserva la stessa distribuzione. Una richiesta con seed dà la stessa risposta letta a freddo, ripresa dalla cache,
  da sola o in parallelo, e qualunque cosa la sessione abbia generato prima. `tools/qualify.sh` controlla Qwen4;
  `tools/nc_qualify.py` controlla NemoChonk end-to-end (protocollo, sessioni, pressione sul serbatoio, KV ibrida
  VRAM/RAM, servizio HTTP e visione).
- **Pesi intatti.** La conversione di Qwen4 riordina i byte quantizzati del GGUF (nessun tensore sotto 4 bit; gli
  esperti restano a Q6). NemoChonk legge direttamente il GGUF Maya-M IQ3_S e riordina i pesi in memoria al caricamento.
  Entrambi i motori usano una cache KV a 6 bit.
- **Si tiene ciò che si misura.** Una velocità vale a scheda libera, contro un riferimento preso nella stessa finestra.
  Ciò che non guadagna si toglie dal sorgente.

## Licenza

Il codice originale di questo repository è rilasciato con la [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE): libero da usare, modificare e condividere per scopi non commerciali, con attribuzione. I pesi del modello e gli altri materiali di terzi restano sotto le proprie licenze, da verificare a parte.

## Componenti di terzi

I pesi sono esterni. Verificare le condizioni di licenza prima di offrire il servizio o ridistribuirli.

| | |
|---|---|
| Modello | [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF), tier `UD-Q6_K_XL`. Verificarne la licenza prima di redistribuire file derivati, pack compresi. |
| Template di chat e tokenizer | Dalla release ufficiale [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0). |
| llama.cpp | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT): la libreria `mtmd` nell'encoder delle immagini, il modulo Python `gguf` nei convertitori. |
| CUDA | Toolkit e driver NVIDIA; i motori collegano cuBLAS. |
| NemoChonk | 2026 - Mistral. [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). Quantizzazione Maya-M, proiettore BF16 e riferimento numerico di [Project Maya](https://github.com/mw00/project-maya). Pesi modificati di [Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). |
| Pacchetti Python | Fissati in [`service/requirements.txt`](service/requirements.txt) e [`gateway/requirements.txt`](gateway/requirements.txt). |

Durante lo sviluppo sono stati studiati, come riferimento sugli algoritmi, due motori open source per lo stesso
modello: [Strata](https://github.com/eddoursul/Strata) e qwengine. Nessuna loro parte è collegata o richiesta.
