# ZeroDRAM

Piccoli modelli linguistici su un Mac, o su un altro computer arm64, con pochissima memoria. *([English](README.md))*

ZeroDRAM esegue SmolLM2-135M, un modello di chat con 135 milioni di parametri, con un picco di **6,6 MB di memoria per l'intero
processo** in una chat breve: pesi, conversazione, tokenizer e programma. Con un testo di partenza di 1.024 token sono 9 MB. In
questo modo scrive circa 54 token al secondo. Senza limite, e con la forma `-fast` del file, più grande, arriva a circa
770. Le risposte sono le stesse nei due casi, bit per bit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.svg">
  <img src="docs/memory-light.svg" width="760" alt="Picco di memoria con un testo di 1.024 token: ZeroDRAM da 9 a 42 MB, llama.cpp da 135 a 284 MB">
</picture>

Lo stesso testo di partenza e i token che lo seguono, sullo stesso MacBook Air M4:

|  | limite | picco di memoria | testo di 1.024 token | token successivo |
| --- | --- | --- | --- | --- |
| ZeroDRAM, `compact-135m-fast` | nessuno | 27 MB | 101 ms | 1,4 ms |
| ZeroDRAM, `exact-135m-fast` | nessuno | 42 MB | 100 ms | 1,6 ms |
| ZeroDRAM, `compact-135m` | il minimo | 9 MB | 289 ms | 30 ms |
| ZeroDRAM, `exact-135m` | il minimo | 12 MB | 443 ms | 41 ms |
| llama.cpp, Q8_0 | nessuno | 284 MB | 981 ms | 2,4 ms |
| llama.cpp, Q4_K_M | nessuno | 197 MB | 1.229 ms | 2,2 ms |
| llama.cpp, Q4_0 | nessuno | 231 MB | 871 ms | 1,8 ms |
| llama.cpp, Q8_0, sulla GPU | nessuno | 135 MB | 151 ms | 4,9 ms |

Il picco è la memoria massima del processo. I pesi soltanto mappati dal loro file non sono compresi, per tutti e due i programmi:
senza limite occupano anche la cache del sistema, che gli altri programmi possono riprendersi. Con un limite lì non resta niente,
e la velocità la decide il disco. Per llama.cpp vale il migliore fra quattro e otto thread, con la versione compresa in Ollama
0.32.14; una che usa la libreria Accelerate di Apple ha letto il testo in 469 ms. llama.cpp esegue molti più modelli su molti più
computer: qui si parla solo di modelli piccoli in poca memoria. Tutti i numeri, le impostazioni e come ripeterli:
[docs/results.md](docs/results.md) (in inglese).

## Perché basta così poco

* **I pesi compressi si moltiplicano così come sono.** Un blocco di pesi viene decodificato nei registri e usato subito. Non esiste mai una
  copia decompressa, nemmeno di un solo strato.
* **I pesi possono restare sul disco.** Con `--memory` il programma rilegge a ogni passaggio quello che non entra, a blocchi
  grandi e in anticipo sui calcoli, senza riempire la cache del sistema.
* **Anche le conversazioni escono dalla memoria**, in un file temporaneo senza nome, cifrato con una chiave che esiste solo in memoria.
* **Un passaggio, più token.** Rileggere i pesi per un solo token sarebbe uno spreco. Il programma quindi prova a indovinare i
  token successivi, dal testo stesso, da una tabella nel file dei pesi o con un modello più piccolo, e li verifica tutti in un
  passaggio, anche alternative per lo stesso punto. Un'ipotesi sbagliata costa un po' di tempo e non cambia mai la risposta.
* **File compatti.** Un compressore scritto per questo motore salva il modello da 135M in 67 MB. Nelle nostre misure è più vicino
  all'originale della solita versione INT8 da 135 MB: nei libri, nelle altre lingue e nelle chat. È vicino all'originale più o
  meno quanto il Q4_K_M di llama.cpp, che per questo modello occupa 105 MB.

[docs/architecture.md](docs/architecture.md) spiega il motore e [docs/compression.md](docs/compression.md) il compressore (in inglese).

## Provalo

Servono un computer arm64, un compilatore C++20 (su Mac: `xcode-select --install`) e, per creare il file dei pesi, Python 3.10 o più
recente con i pacchetti `numpy` e `onnx`. Il programma da solo non ha bisogno né di Python né di altre librerie.

```bash
./build.sh
EXACT=1 tools/make.sh 135m
python/zerodram/zerodram chat models/exact-135m.zdram --memory 20
```

La seconda riga scarica da Hugging Face la versione INT8 di SmolLM2-135M (136 MB), la controlla e la converte: finito il download
bastano pochi secondi. Senza `EXACT=1` lo script crea anche il file compatto, in circa mezz'ora. Questo repository non contiene
pesi.

## Quale file

| | esatto | compatto |
|---|---|---|
| pesi | quelli INT8 della versione pubblica, invariati | interi calcolati dal compressore in `python/zerodram/compress.py` |
| risultati | gli stessi della versione pubblica, bit per bit¹ | vicini all'originale in virgola mobile |
| dimensione per 135M, 360M | 95 MB, 231 MB | 67 MB, 191 MB |
| memoria di una conversazione | 21,8 KB per token (135M) | 7,9 KB per token |

¹ Con `domain='prompt'` nell'interfaccia Python, l'aritmetica di ONNX Runtime. Il programma e il server usano invece una scala per
ogni token, così una risposta non dipende da come il testo è stato diviso.

Entrambi esistono in due forme con gli stessi numeri: quella normale e `-fast`, più grande dal 18% al 25%. Conviene `-fast` se non metti un
limite, e l'altra se lo metti, perché allora decide il disco. Con risposte intere a otto domande:

| file dei pesi | limite | picco di memoria del processo | file dei pesi nella cache del sistema | token al secondo |
| --- | --- | --- | --- | --- |
| `compact-135m` | il minimo | 6,6 MB | 0 | 54 |
| `compact-135m-fast` | nessuno | 6,9 MB | fino a 83 MB | 770 |
| `exact-135m` | il minimo | 9,0 MB | 0 | 38 |
| `exact-135m-fast` | nessuno | 10,6 MB | fino a 112 MB | 703 |
| `compact-360m` | il minimo | 7,9 MB | 0 | 22 |
| `compact-360m-fast` | nessuno | 9,7 MB | fino a 235 MB | 351 |
| `exact-360m` | il minimo | 10,8 MB | 0 | 14 |
| `exact-360m-fast` | nessuno | 14,4 MB | fino a 275 MB | 338 |

## Il programma

```
zerodram chat  MODEL [options]          talk in the terminal
zerodram run   MODEL [options] [TEXT]   answer once: TEXT, or what comes from standard input
zerodram serve MODEL [options]          OpenAI-style server and a chat page, for this computer only
zerodram bench MODEL [options]          speed and memory
zerodram info  MODEL                    what the file holds
zerodram version

--memory MB       limit for the whole program, with the same results: weights that do not fit are read from
                  the file again and again, conversations stay in a temporary file, encrypted with a key
                  that exists only in memory. Without it the system keeps the weight file in its cache
--ram-only        with --memory: conversations stay in memory, on top of the limit
--draft MODEL     a smaller model with the same tokens writes ahead, and MODEL checks many tokens in one pass:
                  the same answers with fewer reads of its weights. For chat, run and serve
--threads N       threads that work on a pass (4 to 8, by the cores and the memory)
--context N       longest conversation in tokens (what the model allows)
--system TEXT     instruction for the model
--temperature X   0: always the best token (0.2)      --top-p X (0.9)   --top-k N (40)
--seed N          same seed, same answer              --max-tokens N    --stop TEXT
--raw             run: continue the text instead of answering
--port N (8080)   --host ADDRESS (127.0.0.1)          --sessions N (8)  --cache MB (1024)
                  serve: conversations at once, memory for all of them. ZERODRAM_KEY: key that clients must send
--json            run, bench, info: for programs
```

`zerodram serve` risponde a `/v1/chat/completions`, `/v1/completions` e `/v1/models` come l'API di OpenAI, anche in streaming, e
ha una piccola pagina di chat in `/`. Ascolta solo su questo computer, a meno di indicare `--host` e una chiave in `ZERODRAM_KEY`.

```bash
python/zerodram/zerodram serve models/exact-135m.zdram --memory 60 --sessions 4
```

```bash
curl http://localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

Le conversazioni contemporanee condividono ogni passaggio sui pesi. Una risposta non dipende da chi altro viene servito.

## Python

```python
import zerodram as zd

with zd.Model('models/exact-135m.zdram', memory=20e6, flags=zd.DISK) as model, model.session(1024) as chat:
    state = chat.append(model.chat([dict(role='user', content='Name three rivers.')]))
    for _ in range(60):
        token = model.select(state)[0][0, 0]
        text = model.decode([token])
        if not text:  # un token speciale chiude la risposta
            break
        print(text, end='', flush=True)
        state = chat.append([token])
```

Dopo `./build.sh` basta `PYTHONPATH=python`, oppure `pip install .` Le sessioni si possono copiare (`fork`) e accorciare
(`rewind`), e `zd.run` mette i token di più sessioni in un solo passaggio. L'interfaccia C è in
[include/zerodram.h](include/zerodram.h).

## Limiti

* Sono stati provati solo modelli di tipo Llama con teste da 64 dimensioni, la stessa tabella di token in ingresso e in uscita e
  il tokenizer di SmolLM2: le versioni da 135M e 360M. Quella da 1.7B ha la forma giusta, ma abbiamo misurato solo un file con la
  sua forma e pesi senza significato.
* I file compatti non sono il modello originale. Nell'82-90% delle posizioni il file da 135M preferisce lo stesso token
  dell'originale (versione INT8: 80-89%). Sono stati creati e misurati con una sola famiglia di modelli. Il file compatto da 360M
  parte dalla versione INT8, quindi non può essere migliore di quella.
* Sono modelli piccoli: veloci, e spesso si sbagliano.
* Tutte le misure vengono da un solo computer senza ventola. Con un limite la velocità è quella del suo SSD, e rileggere i pesi di
  continuo tiene l'SSD occupato. Sono solo letture: si scrivono soltanto le conversazioni.
* L'unità per le matrici (SME2) si usa da Apple M4 in poi. Gli altri processori arm64 devono avere le istruzioni per il prodotto
  scalare, come tutti i chip Apple e la maggior parte di quelli per server. Su Linux le prove passano con GCC e con Clang e i
  risultati sono quelli del Mac, bit per bit. La velocità lì è misurata solo su una macchina virtuale
  ([docs/results.md](docs/results.md)).

## Prove

```bash
./build.sh && cd tests && PYTHONPATH=../python python3 -m unittest
```

Non serve nessun modello: ne creano di piccoli a caso, confrontano bit per bit tutti i kernel, i numeri di thread, i limiti e le
forme dei file, confrontano i risultati con una versione in NumPy della stessa aritmetica, rovinano file, interrompono chiamate,
riempiono il disco e usano programma e server come farebbe un cliente. [docs/results.md](docs/results.md) elenca le altre
verifiche con i modelli veri.

## Licenza

Apache-2.0, vedi [LICENSE](LICENSE) e [NOTICE](NOTICE). I modelli mantengono la loro licenza; SmolLM2 ha la stessa.
