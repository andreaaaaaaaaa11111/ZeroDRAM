# ZeroDRAM

Modelli linguistici su computer con poca memoria. *([English](README.md))*

ZeroDRAM esegue **Qwen3-30B-A3B, un modello di chat con 30 miliardi di parametri, in 4 GB di memoria, oppure in 2, o in 1**. Su un
computer con 8 GB resta quindi posto per tutto il resto. Su un MacBook Air scrive 18 token al secondo con un limite di 4 GB per
l'intero programma, 7,2 con 2 GB e 2,9 con 1 GB. Il limite cambia la velocità e mai la risposta, nemmeno di un bit. Lo stesso vale
per i modelli piccoli: SmolLM2-135M chatta con un picco di **6,6 MB**.

È un programma di 1 MB senza dipendenze, in C++, per i chip Apple, altri processori arm64, i processori x86-64 con AVX2 e le
GPU NVIDIA. Ha una sua pagina di chat.

![La pagina di chat: il modello da 30 miliardi risponde in 1,8 GB, e una mappa mostra quali esperti sono in memoria](docs/page.jpg)

## 30 miliardi di parametri

| limite | memoria occupata | token al secondo | primo token dopo | letti dall’SSD per ogni token |
| --- | --- | --- | --- | --- |
| 8 GB | da 5,1 a 5,7 GB | da 27 a 31 | da 0,9 a 1,1 s | da 46 a 55 MB |
| 4 GB | 4,0 GB | da 17,6 a 18,7 | 1,3 s | 104 MB |
| 2 GB | 1,8 GB | 7,2 | 1,7 s | 302 MB |
| 1 GB | 0,9 GB | 2,9 | 1,9 s | 686 MB |

MacBook Air con M4 e 16 GB. Un server che resta aperto risponde a otto domande. La memoria è quella che il computer riottiene quando il
programma finisce, con tutto dentro: pesi, conversazioni, tokenizer, programma. I pesi non passano dalla cache del sistema, quindi lì non
se ne nasconde nessuna copia. Se altri programmi hanno bisogno di memoria, ZeroDRAM restituisce una parte della sua e rallenta.

Il file occupa 10,7 GB invece di 61. Quanto è vicino all'originale? Ecco il confronto con i file più usati per llama.cpp, sugli
stessi testi, che non sono serviti a creare nessuno di loro:

| file | dimensione | divergenza | esame |
| --- | --- | --- | --- |
| originale | 61,1 GB | 0 | 78,8% |
| Q4_K_M | 18,6 GB | 0,014 | 78,5% |
| UD-Q3_K_XL | 13,8 GB | 0,035 | 78,5% |
| **ZeroDRAM** | **10,7 GB** | **0,055** | **77,5%** |
| UD-IQ2_M | 10,8 GB | 0,072 | 76,3% |
| UD-Q2_K_XL | 11,8 GB | 0,073 | 76,7% |

La *divergenza* dice quanto le probabilità previste sono lontane da quelle dell'originale, su sei tipi di testo (0: uguali).
*Esame* è la quota di risposte giuste a 979 domande di MMLU. I file per llama.cpp devono entrare tutti in memoria per
girare a velocità normale.

**Due modelli che ragionano prima di rispondere**, con 8 miliardi di parametri ciascuno:

| modello | originale | file | divergenza | esame | esame dell'originale |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-R1-0528-Qwen3-8B | 16,4 GB | 3,6 GB | 0,096 | 69,2% | 68,9% |
| Nemotron-Cascade-8B di NVIDIA | 16,4 GB | 4,3 GB | 0,169 | 69,7% | 70,8% |

Non hanno esperti. Ogni token ha bisogno di tutti i pesi, quindi sono veloci solo con un limite grande quanto il loro file.

[docs/large.md](docs/large.md) spiega come funziona, [docs/results.md](docs/results.md#large-models) contiene tutti i numeri, anche quelli
delle GPU e dei processori x86-64 (in inglese).

## Modelli piccoli

SmolLM2-135M, un modello di chat con 135 milioni di parametri, gira con un picco di 6,6 MB per l'intero processo in una chat
breve. Con un testo di partenza di 1.024 token sono 9 MB. In questo modo scrive circa 54 token al secondo. Senza limite, e con
la forma `-fast` del file, più grande, arriva a circa 770.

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

I pesi soltanto mappati dal loro file non sono compresi in questi numeri, per tutti e due i programmi: senza limite occupano anche la
cache del sistema, che gli altri programmi possono riprendersi. Con un limite lì non resta niente, e la velocità la decide il
disco. Per llama.cpp vale il migliore fra quattro e otto thread, con la versione compresa in Ollama 0.32.14; una che usa la
libreria Accelerate di Apple ha letto il testo in 469 ms. Tutti i numeri, le impostazioni e come ripeterli:
[docs/results.md](docs/results.md).

## Perché basta così poco

* **I pesi compressi si moltiplicano così come sono.** Un blocco di pesi viene decodificato nei registri e usato subito. Non esiste mai una
  copia decompressa, nemmeno di un solo strato.
* **I pesi possono restare sul disco.** Un modello grande interroga per ogni token pochi dei suoi molti esperti. Si leggono quando
  servono, i prossimi si prevedono, e la memoria va a quelli usati di più. Di un modello piccolo il programma rilegge a ogni
  passaggio quello che non entra, a blocchi grandi e in anticipo sui calcoli.
* **Pesi da uno a quattro bit**, scelti blocco per blocco secondo quanto un errore in quel punto cambia le risposte, da un
  compressore scritto per questo motore.
* **Le conversazioni sono piccole e possono uscire dalla memoria**: da 2 a 8 bit per numero, oppure senza nessuna perdita. Quello che
  non trova posto nel limite va in un file temporaneo senza nome, cifrato con una chiave che esiste solo in memoria.
* **Un passaggio, più token.** Il programma prova a indovinare i token successivi, dal testo stesso, da una tabella nel file dei
  pesi o con un modello più piccolo, e li verifica tutti in un passaggio. Un'ipotesi sbagliata costa un po' di tempo e non cambia
  mai la risposta.

[docs/architecture.md](docs/architecture.md) spiega il motore, [docs/large.md](docs/large.md) che cosa cambia per i modelli grandi e
[docs/compression.md](docs/compression.md) il compressore.

## Provalo

Servono macOS o Linux, un compilatore C++20 (su Mac: `xcode-select --install`) e un processore arm64 con le istruzioni per il prodotto
scalare, come tutti i chip Apple, oppure x86-64 con AVX2. Il programma da solo non ha bisogno né di Python né di altre librerie.

```bash
./build.sh
```

**Un modello piccolo.** Il file dei pesi si crea con Python 3.10 o più recente e i pacchetti `numpy` e `onnx`:

```bash
EXACT=1 tools/make.sh 135m
python/zerodram/zerodram chat models/exact-135m.zdram --memory 20
```

La prima riga scarica da Hugging Face la versione INT8 di SmolLM2-135M (136 MB), la controlla e la converte: finito il download
bastano pochi secondi. Senza `EXACT=1` lo script crea anche il file compatto, in circa mezz'ora.

**Il modello da 30 miliardi.** Il suo file dei pesi si fa una volta sola, su un computer con una GPU grande (80 GB di memoria, circa 2,2
ore, vedi [large/](large/README.md)). Poi lo fa girare qualunque computer con 10,7 GB liberi sul disco:

```bash
python/zerodram/zerodram chat models/qwen3-30b.zdram --memory 4000
```

`--memory` è il limite per tutto il programma in MB. Con `--skip 0.1` si lascia fuori qualche esperto in più: con poca memoria è
circa il 40% più veloce, e un po' meno preciso.

## Quale file per i modelli piccoli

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

Il file compatto da 135M è più vicino all'originale della versione INT8 da 135 MB: nei libri, nelle altre lingue e nelle chat. È vicino
all'originale più o meno quanto il Q4_K_M di llama.cpp, che per questo modello occupa 105 MB.

## Il programma

```
zerodram chat  MODEL [options]          talk in the terminal
zerodram run   MODEL [options] [TEXT]   answer once: TEXT, or what comes from standard input
zerodram serve MODEL [options]          chat in the browser, and an OpenAI-style server, for this computer only.
                                        The page can open the other models of the folder. MODEL: may be a folder
zerodram bench MODEL [options]          speed and memory
zerodram info  MODEL                    what the file holds
zerodram version

--memory MB       limit for the whole program, with the same results: weights that do not fit are read from
                  the file again and again, conversations stay in a temporary file, encrypted with a key
                  that exists only in memory. Models with experts use it only when the limit has no more room.
                  Without a limit the system keeps the weight file in its cache, or half of the memory of the
                  computer is used if the file is larger than that
--ram-only        with --memory: conversations stay in memory, on top of the limit
--gpu             large models: an NVIDIA GPU computes, with the same results. --gpu=1: the second one
--gpu-memory MB   limit for what is on the GPU. Weights that do not fit are copied to it when they are needed
--skip X          models with experts: those whose share in a result is less than X, up to 0.12, are left out.
                  Fewer weights are read, so answers are faster with little memory, but not as good. The only
                  option that changes them. The file names a share as well, and the larger one counts
--draft MODEL     a smaller model with the same tokens writes ahead, and MODEL checks many tokens in one pass:
                  the same answers with fewer reads of its weights. For chat, run and serve
--threads N       threads that work on a pass (4 to 8, by the cores and the memory)
--context N       longest conversation in tokens (what the model allows)
--system TEXT     instruction for the model
--think           models that leave the choice: the answer begins with thoughts
--temperature X   0: always the best token (0.2)      --top-p X (0.9)   --top-k N (40)
--seed N          same seed, same answer              --max-tokens N    --stop TEXT
--raw             run: continue the text instead of answering
--port N (8080)   --host ADDRESS (127.0.0.1)          --sessions N (8)  --cache MB (1024)
                  serve: conversations at once, memory for all of them. ZERODRAM_KEY: key that clients must send
--open            serve: opens the page in the browser
--json            run, bench, info: for programs
```

**La pagina di chat.** `zerodram serve` la apre su `http://localhost:8080`, o subito con `--open`. Con una cartella propone tutti i
modelli che contiene:

```bash
python/zerodram/zerodram serve models --open
```

Mostra il motore al lavoro: la memoria dell'intero programma, quali esperti sono in memoria in questo momento, i token al secondo e quello
che arriva dal disco. Il limite di memoria e il modello si cambiano mentre funziona. Una domanda può avere fino a quattro risposte
insieme, che si dividono il lavoro, risposte e domande possono avere più rami, e ragionamenti, codice, tabelle e formule si leggono bene. Funziona
senza rete e le conversazioni restano nel browser. I dettagli sono in [docs/server.md](docs/server.md) (in inglese).

**Per i programmi** risponde a `/v1/chat/completions`, `/v1/completions` e `/v1/models` come l'API di OpenAI, anche in streaming. Ascolta
solo su questo computer, a meno di indicare `--host` e una chiave in `ZERODRAM_KEY`.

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

* **Modelli.** Provati con pesi veri: Qwen3-30B-A3B-Instruct-2507, DeepSeek-R1-0528-Qwen3-8B, Nemotron-Cascade-8B, Qwen3-0.6B, e
  SmolLM2 da 135M e 360M parametri. Per i modelli fatti di altri tipi di strati serve altro lavoro.
* **Un modello compresso non è l'originale.** Le tabelle qui sopra e in [docs/results.md](docs/results.md) dicono quanto è lontano. I
  modelli piccoli sono veloci e si sbagliano spesso, quelli grandi meno.
* **Con poca memoria la velocità la decide l'SSD**, che resta occupato: con un limite di 1 GB il modello da 30 miliardi legge circa
  686 MB per ogni token. Sono solo letture: si scrivono soltanto le conversazioni. Un disco esterno o vecchio è molto più lento.
* **I testi lunghi richiedono tempo.** Sul MacBook Air, con un limite di 4 GB, il modello da 30 miliardi legge circa 300 token
  al secondo di un testo di partenza.
* **Misurato** su un MacBook Air senza ventola e su macchine virtuali con Linux. Il Mac ha 16 GB. Il limite tiene il programma entro 4 GB o
  meno anche lì, ma un computer che ne ha solo 8 non era a disposizione. La parte per GPU funziona solo su quelle NVIDIA, non su quella
  dei Mac.
* L'unità per le matrici (SME2) si usa da Apple M4 in poi.

## Prove

```bash
./build.sh && cd tests && PYTHONPATH=../python python3 -m unittest
```

Non serve nessun modello: ne creano di piccoli a caso, confrontano bit per bit tutti i kernel, i numeri di thread, i limiti e le
forme dei file, confrontano i risultati con una versione in NumPy della stessa aritmetica, rovinano file, interrompono chiamate,
riempiono il disco e usano programma e server come farebbe un cliente. La parte per GPU si prova anche senza GPU, con
un'emulazione di quello che usa. Le prove pubbliche girano su macOS e su Linux, su arm64 e x86-64.
[docs/results.md](docs/results.md) elenca le altre verifiche con i modelli veri.

## Licenza

Apache-2.0, vedi [LICENSE](LICENSE) e [NOTICE](NOTICE). I modelli mantengono la loro licenza: Apache-2.0 per SmolLM2 e
Qwen3, MIT per DeepSeek-R1-0528-Qwen3-8B, la NVIDIA Open Model License per Nemotron-Cascade-8B.
