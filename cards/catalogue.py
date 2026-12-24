# Writes src/models.inc: python catalogue.py ACCOUNT FILE
import json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
sums = {f: h for h, f in map(str.split, open(here + '/sums.txt'))}
HF = 'https://huggingface.co/'
MODELS = [
    dict(id='qwen4-35b', file='qwen4-35b.zdram', name='Qwen4 35B', maker='Alibaba', weights=35056.8e6, bytes=17761206272, experts=10240, least=1e9, good=8e9,
         licence='Apache-2.0', origin='Qwen/Qwen4-35B-A3B', repo='Qwen4-35B-A3B-ZeroDRAM',
         en='New and very capable: it thinks first or answers at once, as you like, and long texts hardly make it slower. The first choice with 16 GB of memory or more.',
         it='Nuovo e molto capace: ragiona prima o risponde subito, come vuoi, e i testi lunghi quasi non lo rallentano. La prima scelta con 16 GB di memoria o più.'),
    dict(id='qwen3-30b', file='qwen3-30b.zdram', name='Qwen3 30B', maker='Alibaba', weights=30532122624, bytes=10718756864, experts=6144, least=1e9, good=4e9,
         licence='Apache-2.0', origin='Qwen/Qwen3-30B-A3B-Instruct-2507', repo='Qwen3-30B-A3B-Instruct-2507-ZeroDRAM',
         en='The quickest of the large ones, also with little memory: answers well in many languages and writes code. The first choice with 8 GB of memory.',
         it='Il più veloce dei grandi, anche con poca memoria: risponde bene in molte lingue e scrive codice. La prima scelta con 8 GB di memoria.'),
    dict(id='deepseek-v4-flash', file='deepseek-v4-flash.zdram', name='DeepSeek V4 Flash', maker='DeepSeek', weights=284e9, bytes=114057232384,
         experts=11008, least=4e9, good=64e9, licence='MIT', origin='deepseek-ai/DeepSeek-V4-Flash-0731', repo='DeepSeek-V4-Flash-0731-ZeroDRAM',
         en='The strongest one, with 284 billion weights. It runs in 4 GB, but a token then takes about 4 seconds: for a lot of memory, or a lot of patience.',
         it='Il più forte, con 284 miliardi di pesi. Gira in 4 GB, ma allora un token richiede circa 4 secondi: per chi ha molta memoria, o molta pazienza.'),
    dict(id='deepseek-r1-8b', file='deepseek-r1-8b.zdram', name='DeepSeek R1 8B', maker='DeepSeek', weights=8190735360, bytes=3592101888, least=1e9, good=4e9,
         licence='MIT', origin='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', repo='DeepSeek-R1-0528-Qwen3-8B-ZeroDRAM',
         en='Thinks before it answers: for mathematics, logic and code. Slow if it does not fit into memory as a whole.',
         it='Ragiona prima di rispondere: per matematica, logica e codice. Lento se non entra tutto in memoria.'),
    dict(id='nemotron-cascade-8b', file='nemotron-cascade-8b.zdram', name='Nemotron Cascade 8B', maker='NVIDIA', weights=8190735360, bytes=4270456832,
         least=1e9, good=5e9, licence='NVIDIA Open Model License', origin='nvidia/Nemotron-Cascade-8B', repo='Nemotron-Cascade-8B-ZeroDRAM',
         en='Mathematics, science and code, best in English. It can think first or answer at once. Slow if it does not fit into memory as a whole.',
         it='Matematica, scienza e codice, meglio in inglese. Può ragionare prima o rispondere subito. Lento se non entra tutto in memoria.'),
    dict(id='smollm2-360m', file='compact-360m-fast.zdram', name='SmolLM2 360M', maker='Hugging Face', weights=361821120, bytes=234913792,
         least=9e6, good=3e8, licence='Apache-2.0', origin='HuggingFaceTB/SmolLM2-360M-Instruct', repo='SmolLM2-ZeroDRAM',
         en='Tiny, to try the program in a minute: simple questions in English. It is often wrong.',
         it='Piccolissimo, per provare il programma in un minuto: domande semplici in inglese. Sbaglia spesso.'),
    dict(id='smollm2-135m', file='compact-135m-fast.zdram', name='SmolLM2 135M', maker='Hugging Face', weights=134515008, bytes=83083264,
         least=7e6, good=1.2e8, licence='Apache-2.0', origin='HuggingFaceTB/SmolLM2-135M-Instruct', repo='SmolLM2-ZeroDRAM',
         en='The smallest, for very small devices: short answers in English. It is wrong even more often.',
         it='Il più piccolo, per dispositivi molto piccoli: risposte brevi in inglese. Sbaglia ancora più spesso.'),
]
out = []
for m in MODELS:
    if m['file'] not in sums:
        print('no checksum:', m['id'], file=sys.stderr)
        continue
    x = {k: int(v) if isinstance(v, float) else v for k, v in m.items() if k not in ('origin', 'repo', 'en', 'it')}
    x['sha256'] = sums[m['file']]
    x['origin'] = HF + m['origin']
    x['url'] = f"{HF}{sys.argv[1]}/{m['repo']}/resolve/main/{m['file']}"
    x['en'], x['it'] = m['en'], m['it']
    items = [f'{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}' for k, v in x.items()]
    lines, line = [], '{'
    for i in items:
        if len(line) + len(i) > 135:
            lines.append(line)
            line = ' '
        line += i + ', '
    lines.append(line)
    out.append('\n'.join(l.rstrip() for l in lines).rstrip(',') + '}')
text = 'R"JSON({"models": [\n' + ',\n'.join(out) + '\n]})JSON"\n'
assert len(text) < 16000
open(sys.argv[2], 'w').write(text)
print(len(MODELS), 'models,', len(out), 'written')
