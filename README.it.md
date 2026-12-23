# ZeroDRAM

Piccoli modelli linguistici su un Mac, o su un altro computer arm64, con pochissima memoria. *([English](README.md))*

ZeroDRAM esegue SmolLM2-135M, un modello di chat con 135 milioni di parametri, con un picco di **@@peak_it@@ MB di memoria per l'intero
processo**: pesi, conversazione, tokenizer e programma. In questo modo scrive circa @@speed_low@@ token al secondo. Senza limite, e con la forma
`-fast` del file, più grande, arriva a circa @@speed_high@@. Le risposte sono le stesse nei due casi, bit per bit.

@@table_main_it@@

Il picco è la memoria massima del processo. Senza limite il file dei pesi occupa anche la cache del sistema, che ogni altro programma può
riprendersi. Misure su un MacBook Air M4, con risposte intere a otto domande. Tutti i numeri e come ripeterli:
[docs/results.md](docs/results.md) (in inglese).

## Perché basta così poco

* **I pesi compressi si moltiplicano così come sono.** Un blocco di pesi viene decodificato nei registri e usato subito. Non esiste mai una
  copia decompressa, nemmeno di un solo strato.
* **I pesi possono restare sul disco.** Con `--memory` il programma rilegge a ogni passaggio quello che non entra, a blocchi grandi e in anticipo
  sui calcoli, senza riempire la cache del sistema.
* **Anche le conversazioni escono dalla memoria**, in un file temporaneo senza nome, cifrato con una chiave che esiste solo in memoria.
* **Un passaggio, più token.** Rileggere i pesi per un solo token sarebbe uno spreco. Il programma quindi prova a indovinare i token successivi,
  dal testo stesso, da una tabella nel file dei pesi o con un modello più piccolo, e li verifica tutti in un passaggio, anche alternative per lo stesso punto. Un'ipotesi
  sbagliata costa un po' di tempo e non cambia mai la risposta.
* **File compatti.** Un compressore scritto per questo motore salva il modello da 135M in 67 MB. Nelle nostre misure è più vicino
  all'originale della solita versione INT8 da 135 MB: sui libri, su altre lingue e, per divergenza, anche nelle chat.

[docs/architecture.md](docs/architecture.md) spiega il motore e [docs/compression.md](docs/compression.md) il compressore (in inglese).

## Provalo

Servono un computer arm64, un compilatore C++20 (su Mac: `xcode-select --install`) e, per creare il file dei pesi, Python 3.10 o più
recente con i pacchetti `numpy` e `onnx`. Il programma da solo non ha bisogno né di Python né di altre librerie.

```bash
./build.sh
EXACT=1 tools/make.sh 135m
python/zerodram/zerodram chat models/exact-135m.zdram --memory 20
```

La seconda riga scarica da Hugging Face la versione INT8 di SmolLM2-135M (136 MB), la controlla e la converte: finito il download bastano pochi
secondi. Senza `EXACT=1` lo script crea anche il file compatto, in circa mezz'ora. Questo repository non contiene pesi.

## Quale file

| | esatto | compatto |
|---|---|---|
| pesi | quelli INT8 della versione pubblica, invariati | interi calcolati dal compressore in `python/zerodram/compress.py` |
| risultati | gli stessi della versione pubblica, bit per bit¹ | vicini all'originale in virgola mobile |
| 135M, 360M | 95 MB, 231 MB | 67 MB, @@size360@@ MB |
| memoria di una conversazione | @@kv_exact@@ KB per token (135M) | 7,9 KB per token |

¹ Con `domain='prompt'` nell'interfaccia Python, l'aritmetica di ONNX Runtime. Il programma e il server usano invece una scala per ogni token,
così una risposta non dipende da come il testo è stato diviso.

Entrambi esistono in due forme con gli stessi numeri: quella normale e `-fast`, più grande dal 18% al 25%. Conviene `-fast` se non metti un
limite, e l'altra se lo metti, perché allora decide il disco.

## Il programma

```
@@help@@
```

`zerodram serve` risponde a `/v1/chat/completions`, `/v1/completions` e `/v1/models` come l'API di OpenAI, anche in streaming, e ha una piccola
pagina di chat in `/`. Ascolta solo su questo computer, a meno di indicare `--host` e una chiave in `ZERODRAM_KEY`.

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

Dopo `./build.sh` basta `PYTHONPATH=python`, oppure `pip install .` Le sessioni si possono copiare (`fork`) e accorciare (`rewind`), e `zd.run`
mette i token di più sessioni in un solo passaggio. L'interfaccia C è in [include/zerodram.h](include/zerodram.h).

## Limiti

* Sono stati provati solo modelli di tipo Llama con teste da 64 dimensioni, la stessa tabella di token in ingresso e in uscita e il tokenizer di
  SmolLM2: le versioni da 135M e 360M. Quella da 1.7B ha la forma giusta, ma abbiamo misurato solo un file con la sua forma e pesi senza
  significato.
* I file compatti non sono il modello originale. @@limit_quality_it@@ Sono stati creati e misurati con una sola famiglia di modelli. Il file
  compatto da 360M parte dalla versione INT8, quindi non può essere migliore di quella.
* Sono modelli piccoli: veloci, e spesso si sbagliano.
* Tutte le misure vengono da un solo computer senza ventola. Con un limite la velocità è quella del suo SSD, e rileggere i pesi di continuo tiene
  l'SSD occupato. Sono solo letture: si scrivono soltanto le conversazioni.
* L'unità per le matrici (SME2) si usa da Apple M4 in poi. Gli altri processori arm64 devono avere le istruzioni per il prodotto scalare, come
  tutti i chip Apple e la maggior parte di quelli per server. Linux è previsto nel codice e nelle prove di questo repository, ma non abbiamo potuto
  fare misure.

## Prove

```bash
./build.sh && cd tests && PYTHONPATH=../python python3 -m unittest
```

Non serve nessun modello: ne creano di piccoli a caso, confrontano bit per bit tutti i kernel, i numeri di thread, i limiti e le forme dei file,
confrontano i risultati con una versione in NumPy della stessa aritmetica, rovinano file, interrompono chiamate, riempiono il disco e usano
programma e server come farebbe un cliente. [docs/results.md](docs/results.md) elenca le altre verifiche con i modelli veri.

## Licenza

Apache-2.0, vedi [LICENSE](LICENSE) e [NOTICE](NOTICE). I modelli mantengono la loro licenza; SmolLM2 ha la stessa.
