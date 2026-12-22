# Documentazione di Blackjack

*[English](README.md)*

Guida per installare, eseguire e sviluppare Blackjack.

| | |
|---|---|
| [install.it.md](install.it.md) | Requisiti, build, modelli, pack, profilo del driver facoltativo |
| [usage.it.md](usage.it.md) | Avvio e arresto del servizio, chiamate API, prove, aggiornamenti, rollback |
| [api.it.md](api.it.md) | API compatibile OpenAI: endpoint, thinking, campionamento, immagini, tool |
| [engine.it.md](engine.it.md) | I due motori: modello, formati, memoria, protocollo, impostazioni, mappa dei sorgenti |
| [performance.it.md](performance.it.md) | Dove va il tempo, cosa è rimasto e cosa è stato provato |

Alla radice del repository, [README.it.md](../README.it.md) ha panoramica, numeri misurati, avvio rapido e licenza.
Il gateway ha la sua guida in [gateway/README.it.md](../gateway/README.it.md).

## Quattro comandi per partire (Qwen4)

```sh
python3 scripts/setup                 # ambiente Python in .build/venv
.build/venv/bin/python service/chat_assets.py
scripts/fetch-model && scripts/convert-model
cmake -S engine -B .build/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build .build/build --parallel 2
scripts/build-vision-encoder
tools/qualify.sh .build/build/bjn-sm75 first
scripts/release .build/build && scripts/start
```

Il servizio ascolta su `http://127.0.0.1:8094/v1`, legge la chiave bearer da `.build/api/endpoint.key` e serve
`qwen4-35b-a3b-abliterated-q6`. NemoChonk (`bjn-nc`) vuole una build propria; vedi
[install.it.md](install.it.md#nemochonk-bjn-nc).

## Come è fatto

- **`engine/`** e **`engine-nc/`** sono i due motori CUDA. Lavorano a ID di token e parlano un protocollo a righe su
  stdin.
- **`service/`** avvolge un motore con l'API OpenAI, tokenizer e template di chat; **`gateway/`** aggiunge login
  dell'organizzazione, chiavi personali e limiti per membro.
- **`scripts/`** sono i punti d'ingresso per un'installazione vera; **`tools/`** qualificano i motori e li misurano.
- **`convert/`** e **`vision_encoder/`** sono solo per Qwen4: i pack nativi e l'encoder delle immagini.
- Sulla GPU sta un motore alla volta: il servizio lo avvia come processo figlio e rifiuta di partire se un altro
  processo è sulla scheda.
