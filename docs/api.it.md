# L'API

*[English](api.md)*

Il servizio espone il motore con le API OpenAI: Chat Completions, Responses e Completions.

| | |
|---|---|
| Base URL | `http://HOST:8094/v1` |
| Autenticazione | `Authorization: Bearer CHIAVE`, la chiave del servizio (non una chiave OpenAI). `GET /health` non la richiede. |
| Modello attivo | `qwen4-35b-a3b-abliterated-q6` oppure `nemochonk-nano-95b-heretic` |

Oltre ai campi OpenAI, la voce di `/v1/models` porta ciò che serve a un client per configurarsi: `context_length`,
`max_completion_tokens`, `default_max_completion_tokens`, `capabilities`, `sampling_defaults` e `reasoning` (il
parametro, i suoi livelli, il default, il campo di uscita).

Tutti i client con la stessa chiave condividono una sola area di fiducia: il servizio non è multi-tenant (lo è il
[gateway](../gateway/README.it.md)). Il server non esegue mai un tool: il modello propone la chiamata, il client la
esegue e rimanda il risultato.

## Cosa è supportato

| API | |
|---|---|
| `GET /v1/models`, `/v1/models/{id}` | Il modello attivo. |
| `POST /v1/chat/completions` | Ruoli system/developer/user/assistant/tool, testo e immagini, function tools con `tool_choice` `auto`/`none`/`required`/un nome, più chiamate, `parallel_tool_calls`, streaming con delta di testo, reasoning e tool, `stop` fino a quattro stringhe. |
| `POST /v1/responses` | Testo o una lista di item, `instructions`, function tools, `function_call_output`, `previous_response_id`, `store:false`, eventi di streaming tipizzati. |
| `GET`/`DELETE /v1/responses/{id}` | Risposte salvate dallo stesso processo: in memoria, 30 minuti, al massimo 64 risposte o 32 MB. Un riavvio le dimentica. |
| `POST /v1/completions` | Un prompt di testo o una sequenza di ID di token, streaming, `stop`, usage. |
| `GET /health` | `{"ready": true}` quando il motore ha caricato; nessuna autenticazione. |
| Output strutturato | Chat `response_format`, Responses `text.format`: `text`, `json_object`, `json_schema`. La risposta è **validata**, non generata con una grammatica: una violazione è un errore esplicito. |

**Limiti.** `n=1`. `max_completion_tokens` fino a 393.216 per Qwen4 o 262.144 per NemoChonk (reasoning e risposta insieme), default 32.768. I profili di esempio ammettono
520.000 token per richiesta e condividono 1.605.632 posizioni sulla GPU per Qwen4 o 2.097.152 posizioni nel serbatoio ibrido VRAM/RAM per NemoChonk. Nessun tetto al numero di messaggi;
corpo HTTP fino a 32 MB. Un prompt non viene mai troncato in silenzio: se prompt e completamento non entrano, 400
`context_length_exceeded`.

**Concorrenza.** Quattro generazioni contemporanee di default; oltre, 429 `engine_busy`. Le richieste che generano
insieme condividono il lavoro del motore, quindi quattro emettono in tutto più di una da sola, ciascuna a velocità più
bassa. Una risposta non dipende da chi altro è in corso. Quando le conversazioni delle richieste in corso non entrano
insieme nel contesto, una richiesta aspetta il suo turno invece di fallire: cresce il tempo al primo token, nient'altro
cambia. Una richiesta che continua il prompt di una ancora in corso la aspetta e riprende dalla sua conversazione.
Come il motore mette in coda le richieste e sposta le conversazioni fra VRAM, RAM e disco:
[engine.it.md](engine.it.md#conversazioni-contesto-e-code).

**Errori.** Opzioni non supportate o contesto insufficiente → 400, credenziali errate → 401, motore non pronto → 503.
Dopo l'apertura di uno stream, un errore è un evento dello stream.

**Cache fra turni.** Una richiesta che ripete l'inizio di una conversazione già vista dal motore ne riusa lo stato:
viene letta solo la parte nuova del prompt. Non serve alcun parametro. Le conversazioni inattive passano in RAM e poi
su disco, e sopravvivono a un riavvio del servizio.

**Interruzione.** Chiudere la connessione cancella la richiesta, in streaming o no, anche mentre aspetta o legge il
prompt.

Non c'è: generazione di immagini, audio o video, embedding, file e vector store, Assistants, Batch, tool ospitati,
Realtime.

## Thinking

NemoChonk pensa sempre e accetta `low`, `high` (default) e `max`: `none`, `minimal`, `off` e `enable_thinking=false`
selezionano `low`, `medium` seleziona `high`, `xhigh` seleziona `max`.

Come nella scheda di `Qwen/Qwen4-35B-A3B`: `reasoning_effort` vale `xhigh`, `high` (default), `low` oppure `off`;
`enable_thinking=false` equivale a `off`; `preserve_thinking` (default `true`) conserva nel prompt il reasoning dei
turni precedenti. I tre si passano al primo livello della richiesta o dentro `chat_template_kwargs`. I nomi OpenAI
`none`, `minimal` e `medium` sono accettati come `off`, `low` e `high`.

In Chat Completions il reasoning arriva in `message.reasoning_content` (`delta.reasoning_content` in streaming),
separato da `content`. Un client agentico lo rimanda nei turni successivi. In Responses l'effort è `reasoning.effort`
e il reasoning è l'item di tipo `reasoning`.

## Campionamento

NemoChonk usa `temperature=1`, `top_p=1`, `top_k=0`, `min_p=0.005`, `presence_penalty=0`.
Solo NemoChonk accetta `min_p` (intervallo 0–1). Default di Qwen4:

| Modalità | `temperature` | `top_p` | `top_k` | `presence_penalty` |
|---|---:|---:|---:|---:|
| Thinking (`xhigh`, `high`, `low`) | 1.0 | 0.95 | 20 | 0.0 |
| Senza thinking (`off`) | 0.7 | 0.80 | 20 | 1.5 |

Una richiesta può impostare `temperature` (0–2; 0 sceglie sempre il token più probabile), `top_p`, `top_k`, `min_p`
(solo NemoChonk), `seed` e `presence_penalty` (0–2).

**Seed.** Con lo stesso seed la stessa richiesta dà gli stessi token, letta a freddo o ripresa dalla cache, e
qualunque cosa il servizio abbia generato prima.

**Reasoning che si ripete.** Entrambi i motori implementano una guardia a tre stadi nel reasoning (default
`--loop-penalty 1.5` su Qwen4, `0` / spenta su NemoChonk): quando è attiva, se almeno metà degli ultimi 512 token di
reasoning ripete sequenze di sei token già prodotte nel turno, la presence penalty di quel turno sale a
`--loop-penalty`; dopo altri 512 token di ripetizione sale a 2; dopo altri 512 il motore chiude il blocco di reasoning
e il modello prosegue con la risposta o la tool call. La richiesta non riceve errori e nessun testo viene rimosso.
`--loop-penalty 0` all'avvio spegne il meccanismo; `--loop-penalty 1.5` lo attiva su NemoChonk.

## Immagini

Si invia una data URL base64 (PNG, JPEG o WebP), non un percorso né un URL da scaricare: il server non fa richieste
di rete. Ogni immagine fino a 16 MB compressi, 16.384 px per lato e 100 megapixel. Su NemoChonk le immagini fino a
2.200 px (e 3,5 MP) restano un singolo fotogramma con tetto di area a 3.025 celle da 28 × 28 px — il Full HD
(1920 × 1080) resta quindi nativo a 1932 × 1092 (`detail=low` limita il lato lungo a 512 px). Le immagini più grandi
vengono automaticamente scomposte in una panoramica da 1.024 px più una griglia sovrapposta di riquadri etichettati da
1.540 px (`2×2` fino a 5.000 px / 16 MP, `3×2` o `2×3` oltre, oppure strisce `3×1`/`4×1` per rapporti molto larghi o
alti), così ogni riquadro resta nella finestra 2D-RoPE nativa dell'encoder. Ogni riga della griglia di NemoChonk costa
un token per cella più un separatore. Qwen4 mantiene il singolo fotogramma fino al Full HD (1920 × 1080 in entrambi
gli orientamenti; 512 px per `detail=low`, circa 2.040 token per il Full HD a 32 × 32 px/token) e usa la stessa
scomposizione panoramica + riquadri per immagini più grandi.

Non c'è un tetto al numero di immagini: contano nel contesto come il testo, e nei 32 MB del corpo della richiesta.
Un'immagine che il motore ha già letto non costa altro quando lo stesso corpo la riporta, purché il client mandi gli
stessi byte: un'immagine ricompressa è un'altra immagine, e ciò che la segue nel prompt viene riletto.

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI()  # legge OPENAI_BASE_URL e OPENAI_API_KEY
url = 'data:image/png;base64,' + base64.b64encode(Path('foto.png').read_bytes()).decode()
r = client.chat.completions.create(model='qwen4-35b-a3b-abliterated-q6', messages=[{'role': 'user', 'content': [
    {'type': 'image_url', 'image_url': {'url': url}},
    {'type': 'text', 'text': 'Descrivi questa immagine.'}]}])
print(r.choices[0].message.content)
```

## Tool

I nomi con punti, slash o più di 64 caratteri (fino a 256) vengono mappati internamente, e il client riceve
esattamente il nome che ha dichiarato. Le tool call vengono inoltrate senza validazione dello schema lato server, così
i client agentici possono restituire eventuali errori al modello e lasciarlo riprovare.

```python
import json
from openai import OpenAI

client = OpenAI()
model = 'qwen4-35b-a3b-abliterated-q6'
inventory = {'L9': 'cobalto-741'}
tool = {'type': 'function', 'name': 'lookup_shelf', 'description': 'Read a shelf label by item code.',
        'parameters': {'type': 'object', 'properties': {'item': {'type': 'string'}}, 'required': ['item']}}
r = client.responses.create(model=model, tools=[tool], tool_choice='required',
                            input='Look up the shelf for L9, then reply with only its label.')
call, = [i for i in r.output if i.type == 'function_call']
value = inventory[json.loads(call.arguments)['item']]
done = client.responses.create(model=model, previous_response_id=r.id,
                               input=[{'type': 'function_call_output', 'call_id': call.call_id, 'output': value}])
print(done.output_text)
```

