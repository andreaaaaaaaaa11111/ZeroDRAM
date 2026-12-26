# ZeroDRAM

Grandi modelli linguistici su computer con poca memoria. *([English](README.md))*

**Qwen4 35B, un modello di chat con 35 miliardi di pesi, in 4 GB di memoria, oppure in 2. DeepSeek V4 Flash, che ne ha 284 miliardi, in 4
GB.** Sul tuo computer, senza scheda grafica e, dopo il download, senza internet. Su un MacBook Air Qwen4 scrive 29 token al secondo
in 8 GB, 15 in 4 GB e 5,5 in 2 GB, oppure da 16 a 26 con il chip tenuto sotto i 60 °C. DeepSeek V4 in così poca memoria è lento: 1,3 token
al secondo in 8 GB.

**[App per Mac](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip)** ·
**[Programma per Linux](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest)** ·
**[Modelli su Hugging Face](https://huggingface.co/dgjy)**

![L'app: una risposta di Qwen4 35B, e una mappa che mostra quali esperti sono in memoria](docs/app.jpg)

Il limite di memoria cambia la velocità e mai la risposta, nemmeno di un bit. Il programma è 2 MB di C++ senza dipendenze.

## I modelli

| modello | pesi | file | gira con | adatto a |
| --- | --- | --- | --- | --- |
| [**Qwen4 35B**](https://huggingface.co/dgjy/Qwen4-35B-A3B-ZeroDRAM) | 35 miliardi | 17,8 GB | 1 GB, meglio 6 o 8 | nuovo: ragiona prima o risponde subito, e i testi lunghi quasi non lo rallentano |
| [**DeepSeek V4 Flash**](https://huggingface.co/dgjy/DeepSeek-V4-Flash-0731-ZeroDRAM) | 284 miliardi | 114 GB, o 104 | 4 GB, meglio 64 o più | le domande più difficili, con pazienza o molta memoria |
| [**gpt-oss 20B**](https://huggingface.co/dgjy/gpt-oss-20b-ZeroDRAM) di OpenAI | 20,9 miliardi | 11,5 GB | 1 GB, meglio 8 | ragionamento, matematica e codice. Quasi identico all'originale, e veloce con 8 GB |
| [**Qwen3 30B**](https://huggingface.co/dgjy/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) | 30,5 miliardi | 10,7 GB | 1 GB, meglio da 4 a 8 | quasi tutto, in molte lingue. Il più veloce dei grandi e un download più piccolo: buono per cominciare |
| [**DeepSeek R1 8B**](https://huggingface.co/dgjy/DeepSeek-R1-0528-Qwen3-8B-ZeroDRAM) | 8,2 miliardi | 3,6 GB | 4 GB | ragiona prima di rispondere: matematica, logica |
| [**Nemotron Cascade 8B**](https://huggingface.co/dgjy/Nemotron-Cascade-8B-ZeroDRAM) di NVIDIA | 8,2 miliardi | 4,3 GB | 5 GB | come sopra, e sa anche rispondere subito |
| [**SmolLM2 360M**](https://huggingface.co/dgjy/SmolLM2-ZeroDRAM) | 362 milioni | 235 MB | 9 MB | provare il programma in un minuto, inglese semplice |
| [**SmolLM2 135M**](https://huggingface.co/dgjy/SmolLM2-ZeroDRAM) | 135 milioni | 83 MB | 7 MB | dispositivi molto piccoli |

Sono i modelli originali, compressi per questo programma. [Quanto sono vicini agli originali](#quanto-sono-vicini-alloriginale).

## Per cominciare

**Su un Mac:** scarica l'[app](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), decomprimila, spostala
nelle applicazioni e aprila. Scegli un modello, aspetta che finisca il download, scrivi.

L'app non ha un certificato a pagamento di Apple, quindi la prima volta macOS si rifiuta di aprirla. In quel caso vai in Impostazioni di
Sistema → Privacy e sicurezza e premi *Apri comunque*. Basta farlo una volta. Serve macOS 12 o successivo, su un chip Apple o un processore Intel
con AVX2.

**Nel terminale, su Mac o Linux:** con un compilatore C++20 (su un Mac: `xcode-select --install`)

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get qwen4-35b
python/zerodram/zerodram serve --open
```

`get` da solo elenca i modelli. Un download interrotto riprende da dove si era fermato, e ogni file viene controllato. Per Linux c'è anche un
programma già pronto, nelle [versioni pubblicate](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest).

**File.** Trascina sulla pagina un PDF, una scansione, una foto o un file di Word, Excel, PowerPoint o LibreOffice. Questi modelli leggono
solo testo, quindi ZeroDRAM legge il file al posto loro, con il riconoscimento del testo di macOS, o con Tesseract su Linux. Anche questo
succede sul tuo computer. Il modello non vede l'immagine: conosce le parole che contiene e, su un Mac, qualche parola su ciò che mostra.
Legge il file mentre scrivi la domanda. Di un file troppo lungo, come un libro, riceve i passi che c'entrano con la domanda, e la pagina li
mostra.

**Un Mac fresco.** Su un portatile l'app tiene il chip tra 55 e 60 °C. Legge i sensori e usa tanti processori veloci e lenti quanti ne permette quella
temperatura, senza pause. Un MacBook Air, che non ha ventole, scrive così con Qwen4 35B 26 token al secondo all'inizio e circa 17 nelle risposte
lunghe. A piena potenza sono 30, a 76 °C ([misure](docs/results.md#power-and-heat)). Nel pannello puoi scegliere anche *massima* o *fresco*, nel terminale con `--power`. Le risposte sono le stesse.

**Poco spazio sul disco.** Con `--disk MB`, o con la dimensione che scegli nella pagina, restano sul disco solo gli esperti di un modello grande che
usi di più. Gli altri arrivano dalla rete quando servono a una risposta, che quindi è la stessa. E DeepSeek V4 può occupare 104 GB
invece di 114: gli stessi pesi, impacchettati meglio dal tuo computer.

**Chat lunghe.** Una chat non si riempie mai. Quando ha usato il 70% del suo spazio, il modello scrive da solo un riassunto dei messaggi
vecchi, mentre nessuno aspetta. Poi continua con il riassunto e gli ultimi messaggi, e ciò che serve di quelli vecchi per una domanda torna
parola per parola. Tu vedi ancora tutto, puoi leggere il riassunto e puoi annullare. L'anello sotto il testo mostra quanto è piena la chat.
Dietro c'è che cosa occupa lo spazio, e un pulsante per comprimere subito.
[Quanto ricorda il modello](docs/server.md#long-chats) (in inglese).

## Quanta memoria, quanto veloce

Qwen4 35B su un MacBook Air (M4, 16 GB, senza ventola), a piena potenza:

| limite | memoria occupata | token al secondo | primo token dopo | letti dall’SSD per ogni token |
| --- | --- | --- | --- | --- |
| 8 GB | 8,2 GB | da 25 a 31 | da 0,4 a 0,9 s | 27 MB |
| 6 GB | 6,3 GB | 21 | 1,2 s | 59 MB |
| 4 GB | 4,1 GB | 15 | 1,5 s | 116 MB |
| 3 GB | 3,3 GB | 11 | 1,6 s | 173 MB |
| 2 GB | 2,1 GB | 5,5 | 1,7 s | 401 MB |
| 1 GB | 1,2 GB | 1,5 | 2,3 s | 1405 MB |

Un server che resta aperto risponde a otto domande, con 8 GB nella versione 3.2 e con gli altri limiti nella 3.0. La memoria è quella che il computer riottiene quando il programma finisce, con tutto
dentro: pesi, conversazioni, tokenizer, programma. Monitoraggio Attività mostra meno, perché macOS non conta per il programma gli esperti
in memoria: sono pagine del file. Se altri programmi hanno bisogno di memoria, ZeroDRAM restituisce una parte della sua e rallenta.
Mentre un altro programma leggeva file grandi a 2 GB al secondo, come può fare un backup, con 8 GB Qwen4 ha scritto 7 token al secondo, e Qwen3 30B
da 16 a 31.

**Più veloce con poca memoria:** con `--prefer 1`, o con il cursore nell'app, un token prende gli esperti che sono già in memoria, a meno che
un altro sia chiaramente migliore. Con 3 GB Qwen4 35B scrive così 19 token al secondo invece di 11, e con 4 GB 21 invece di 15. Le
risposte cambiano un po', quindi all'inizio è spento. [Quanto cambiano](docs/large.md#the-group-in-memory) (in inglese).

Qwen3 30B sullo stesso computer:

| limite | memoria occupata | token al secondo | primo token dopo | letti dall’SSD per ogni token |
| --- | --- | --- | --- | --- |
| 8 GB | da 7,3 a 8,0 GB | da 30 a 40 | da 0,2 a 0,4 s | da 10 a 19 MB |
| 4 GB | 4,0 GB | da 18 a 19 | 1,4 s | 104 MB |
| 2 GB | 2,0 GB | 6,9 | 1,8 s | 304 MB |
| 1 GB | 1,0 GB | 2,9 | 1,9 s | 694 MB |

gpt-oss 20B sullo stesso computer, con la versione 3.3. I suoi esperti sono grandi, quindi è veloce con 8 GB e lento con meno:

| limite | memoria occupata | token al secondo | primo token dopo | letti dall’SSD per ogni token |
| --- | --- | --- | --- | --- |
| 8 GB | 8,0 GB | da 17 a 36 | da 0,5 a 1,2 s | 38 MB |
| 6 GB | 5,9 GB | da 8 a 23 | da 1,1 a 1,8 s | 134 MB |
| 4 GB | 4,0 GB | da 4 a 9 | da 1,5 a 2,1 s | 458 MB |

DeepSeek V4 Flash ha sempre bisogno di 3,3 GB, e legge 10 MB per ogni esperto che non è in memoria. Su una macchina virtuale con un Intel
Xeon un token ha richiesto 0,75 secondi con un limite di 24 GB, e 0,23 con tutto il file in memoria. Su un'altra con un disco lento, 250 MB
al secondo, 3,6 secondi con un limite di 8 GB e 4,2 con 4 GB. Sul MacBook Air richiede da 0,7 a 0,8 secondi con 8 GB.

I modelli da 8 miliardi non hanno esperti: ogni token ha bisogno di tutti i pesi. Quindi sono veloci solo con un limite grande quanto il loro
file, altrimenti circa quanto il disco impiega a leggere il resto.

**Modelli piccoli.** SmolLM2-135M chatta con un picco di 6,6 MB per l'intero processo, a 54 token al secondo, oppure a 770 senza limite.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.svg">
  <img src="docs/memory-light.svg" width="760" alt="Picco di memoria con un testo di 1.024 token: ZeroDRAM da 9 a 42 MB, llama.cpp da 135 a 284 MB">
</picture>

Tutte le misure, anche su schede grafiche e processori x86-64, e come ripeterle: [docs/results.md](docs/results.md) (in inglese).

## Quanto sono vicini all'originale

La *divergenza* dice quanto le probabilità previste sono lontane da quelle dell'originale, su vari tipi di testo che nessun compressore ha
visto (0: uguali). *Esame* è la quota di risposte giuste a domande di MMLU.

| | file | divergenza | esame | esame dell'originale |
| --- | --- | --- | --- | --- |
| **Qwen4 35B** | 17,8 GB invece di 114 | 0,213 | 76,9% | 77,7% |
| **DeepSeek V4 Flash** | 114 GB invece di 167 | 0,064 | 83,1% | 84,9% |
| **Qwen3 30B** | 10,7 GB invece di 61 | 0,054 | 77,9% | 78,8% |
| **DeepSeek R1 8B** | 3,6 GB invece di 16 | 0,096 | 69,2% | 68,9% |
| **Nemotron Cascade 8B** | 4,3 GB invece di 16 | 0,169 | 69,7% | 70,8% |

**gpt-oss 20B** (11,5 GB invece di 13,8) conserva i suoi esperti come sono, bit per bit. Nelle risposte di 16 conversazioni la divergenza è 0,007, e la parola
più probabile è la stessa 97 volte su 100. È una prova diversa da quella qui sopra, e senza esame ([risultati](docs/results.md#gpt-oss-20b)).

Il confronto con i file più usati di Qwen3 30B per llama.cpp, sugli stessi testi:

| file | dimensione | divergenza | esame |
| --- | --- | --- | --- |
| Q4_K_M | 18,6 GB | 0,014 | 78,5% |
| UD-Q3_K_XL | 13,8 GB | 0,035 | 78,5% |
| **ZeroDRAM** | **10,7 GB** | **0,054** | **77,9%** |
| UD-IQ2_M | 10,8 GB | 0,072 | 76,3% |
| UD-Q2_K_XL | 11,8 GB | 0,073 | 76,7% |

I file per llama.cpp devono entrare tutti in memoria per girare a velocità normale.

## Perché ha bisogno di così poco

* **I pesi compressi vengono moltiplicati così come sono.** Un blocco di pesi viene decodificato nei registri e usato subito. Non esiste mai
  una copia decompressa, nemmeno di un solo strato.
* **I pesi possono restare sul disco.** Per ogni token un modello grande interroga pochi dei suoi molti esperti. Vengono letti quando
  servono, i prossimi vengono previsti, e la memoria va a quelli più usati.
* **Pesi che occupano da uno a quattro bit**, scelti blocco per blocco in base a quanto un errore in quel punto cambia le risposte, da un
  compressore fatto apposta per questo motore.
* **Le conversazioni sono piccole e possono anche uscire dalla memoria**: da 2 a 8 bit per numero, oppure senza nessuna perdita. Ciò che non
  entra nel limite va in un file temporaneo senza nome, cifrato con una chiave che esiste solo in memoria.
* **Un passaggio, più token.** Il programma indovina i prossimi token, dal testo stesso, da una tabella nel file dei pesi o con un modello più
  piccolo, e li controlla tutti in un passaggio. Un tentativo sbagliato costa un po' di tempo e non cambia mai una risposta.

[docs/architecture.md](docs/architecture.md) spiega il motore, [docs/large.md](docs/large.md) che cosa cambia per i modelli grandi e
[docs/compression.md](docs/compression.md) il compressore. Per comprimere un tuo modello: [large/README.md](large/README.md). Sono in inglese.

## Il programma

```
zerodram chat  MODEL [options]          talk in the terminal
zerodram run   MODEL [options] [TEXT]   answer once: TEXT, or what comes from standard input
zerodram serve [MODEL] [options]        chat in the browser, and an OpenAI-style server, for this computer only.
                                        The page can download models and open those of the folder. MODEL: may be a
                                        folder. Without it: the one for downloads
zerodram get   [NAME [FOLDER]]          downloads a model, or goes on with it. Without NAME: the list of models.
                                        A large one can be used before all of it is there
zerodram light MODEL COPY --size MB [--for KINDS]
                                        a lighter copy of a model with experts: those that some kinds of texts hardly
                                        need get coarser weights
zerodram bench MODEL [options]          speed and memory
zerodram info  MODEL                    what the file holds
zerodram version

MODEL             a weight file, or the name of a model that was downloaded with get

--memory MB       limit for the whole program, with the same results: weights that do not fit are read from
                  the file again and again, conversations stay in a temporary file, encrypted with a key
                  that exists only in memory. Models with experts use it only when the limit has no more room.
                  Without a limit the system keeps the weight file in its cache, or half of the memory of the
                  computer is used if the file is larger than that
--ram-only        with --memory: conversations stay in memory, on top of the limit
--gpu             large models: an NVIDIA GPU computes, with the same results. --gpu=1: the second one. With Qwen4 and
                  DeepSeek V4 it has the experts that are used most, and the processor computes the others
--gpu-memory MB   limit for what is on the GPU
--skip X          models with experts: those whose share in a result is less than X, up to 0.12, are left out.
                  Fewer weights are read, so answers are faster with little memory, but not as good. The file
                  names a share as well, and the larger one counts
--prefer X        models with experts and --memory: a token takes the group of experts that is in memory, and others
                  only if they are better by X, from 0 to 3. With 1 answers are 1.4 to 1.7 times as fast if there
                  is little memory, and change a bit, not always in the same way. All other options except --skip
                  and --local leave them as they are
--local           models of which only a part was downloaded, see --disk: nothing comes from the network. The experts that
                  are missing are not asked, the best ones of the others take their place. The answers are not those
                  of the whole model
--draft MODEL     a smaller model with the same tokens writes ahead, and MODEL checks many tokens in one pass:
                  the same answers with fewer reads of its weights. For chat, run and serve
--disk MB         get, for models with experts: at most so much of the file stays on the disk. The experts that are
                  used least are missing, and come from the network when they are needed. This happens without
                  this option, too, if the disk has not enough room for all of a file but for three quarters of it
--light MB        get, for models with experts: this computer makes a lighter copy with about so many MB while the file
                  comes from the network, and keeps nothing else. It is a whole model that needs no network. Its answers
                  are not the same as those of the file: how close they are depends on the size and on --for
--for KINDS       with --light and for light: what the copy is for, for example it,en,code. The other kinds of texts lose
                  more. it Italian, en English, eu other languages of western Europe, ru Slavic ones, zh Chinese,
                  Japanese and Korean, ar other ones, code, math
--power X         on a Mac with an Apple chip: full (as without this option), auto (full until the chip has 58 degrees
                  Celsius, then as much as keeps it there) or cool (the same with 52 degrees). There are
                  no pauses, and the answers are the same
--threads N       threads that work on a pass (4 to 8, by the cores and the memory)
--context N       longest conversation in tokens (what the model allows)
--system TEXT     instruction for the model
--think           models that leave the choice: the answer begins with thoughts
--thoughts N      after so many tokens of thoughts the answer begins (0: no limit)
--no-emoji        only the emojis that you write yourself
--temperature X   0: always the best token (0.2)      --top-p X (0.9)   --top-k N (40)
--seed N          same seed, same answer              --max-tokens N    --stop TEXT
--raw             run: continue the text instead of answering
--port N (8080)   --host ADDRESS (127.0.0.1)          --sessions N (8)  --cache MB (1024)
                  serve: conversations at once, memory for all of them. ZERODRAM_KEY: key that clients must send
--open            serve: opens the page in the browser
--tied            serve: ends when its standard input ends, for programs that start it
--json            run, bench, info: for programs
```

**La pagina.** `zerodram serve` la mostra su `http://localhost:8080`. È la stessa dell'app: chat che si ramificano, fino a quattro risposte
insieme, messaggi in coda, ragionamenti, codice, tabelle, formule, file, l'anteprima delle pagine e delle immagini scritte da un modello, e un
pannello che mostra il motore al lavoro. Il limite di memoria e il modello si possono cambiare mentre lavora. Funziona senza rete, e le conversazioni restano nel tuo browser. I dettagli sono in
[docs/server.md](docs/server.md) (in inglese).

**Per i programmi** risponde a `/v1/chat/completions`, `/v1/completions` e `/v1/models` come l'API di OpenAI, anche in streaming. Ascolta solo
su questo computer, a meno che tu non indichi `--host` e una chiave in `ZERODRAM_KEY`.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Perché il cielo è blu?"}]}'
```

**Per Python:** dopo `./build.sh` basta `PYTHONPATH=python`, oppure `pip install .`

```python
import zerodram as zd

with zd.Model('compact-135m-fast.zdram', memory=20e6, flags=zd.DISK) as model, model.session(1024) as chat:
    state = chat.append(model.chat([dict(role='user', content='Name three rivers.')]))
    for _ in range(60):
        token = model.select(state)[0][0, 0]
        text = model.decode([token])
        if not text:  # un token speciale chiude la risposta
            break
        print(text, end='', flush=True)
        state = chat.append([token])
```

L'interfaccia C è [include/zerodram.h](include/zerodram.h).

## Limiti

* **Solo questi modelli.** Il programma non legge i file per llama.cpp, e i modelli con altri tipi di strati richiedono lavoro.
* **Un modello compresso non è l'originale**, e nessun modello ha sempre ragione.
* **Con poca memoria è l'SSD a decidere la velocità**, e lavora di continuo: con un limite di 2 GB Qwen4 35B legge circa 400 MB
  per ogni token. Legge soltanto; le conversazioni sono l'unica cosa che viene scritta. Un disco esterno o vecchio è molto più lento.
* **I file lunghi richiedono tempo.** Sul MacBook Air Qwen4 35B legge circa 240 token al secondo e Qwen3 30B 300,
  quindi dieci pagine richiedono circa 21 o 17 secondi. La pagina comincia mentre scrivi. Una conversazione può avere 65.536 token con Qwen4,
  circa 120 pagine, e 32.768 con Qwen3. Con un limite di 2 GB sono 12.384 con Qwen4. La pagina comprime la chat prima.
* **Misurato** su un MacBook Air e su macchine virtuali con Linux. Il Mac ha 16 GB. Lì il limite tiene il programma entro 4 GB o meno, ma
  un computer che ha solo 8 GB non era disponibile. La parte per GPU funziona solo sulle GPU NVIDIA, non su quella di un Mac. Non c'è una
  versione per Windows. In WSL 2 il programma per Linux dovrebbe funzionare, ma non è stato provato.

## Test

```bash
./build.sh && cd tests && PYTHONPATH=../python python3 -m unittest
```

Non hanno bisogno di nessun modello: ne creano di piccoli e casuali, confrontano bit per bit tutti i kernel, i numeri di thread, i limiti e le forme
dei file, confrontano i risultati con una versione in NumPy della stessa aritmetica, danneggiano file, interrompono chiamate e download, riempiono
il disco, e usano il programma, il server e l'app come farebbe una persona. I test pubblici girano su macOS e su Linux, su arm64 e x86-64.
[docs/results.md](docs/results.md) elenca le altre verifiche con i modelli veri.

## Licenza

Apache-2.0, vedi [LICENSE](LICENSE) e [NOTICE](NOTICE). I modelli mantengono la loro licenza: Apache-2.0 per Qwen3, Qwen4 e
SmolLM2, MIT per DeepSeek, la NVIDIA Open Model License per Nemotron.
