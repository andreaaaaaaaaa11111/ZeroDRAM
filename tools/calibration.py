"""Texts and questions for `python -m zerodram samples`, from public sources: the material behind the compact files of
docs/results.md.

    calibration.py GUTENBERG.zip UDHR.zip OUT_DIRECTORY

The two archives are the corpora `gutenberg` and `udhr` of NLTK. Code comes from the standard library of the Python that
runs this script, and lists, tables and logs are made up. Four books and all texts in the languages that the
measurements use are left out."""
import glob
import json
import random
import sys
import sysconfig
from pathlib import Path
from zipfile import ZipFile

R = random.Random(7)
WINDOW = 1050  # characters that make about 257 tokens in English

TOPICS = (
    'volcanoes|the history of bread|electric cars|bees|the French Revolution|recursion|budgeting|yoga|jazz|the Moon|'
    'glaciers|antibiotics|chess|coffee|democracy|dinosaurs|earthquakes|fractions|gravity|hydropower|inflation|insects|'
    'the internet|job interviews|kites|language learning|magnets|migration of birds|mountains|neural networks|'
    'the ocean|olive oil|optical illusions|penguins|pottery|probability|public speaking|rainbows|recycling|rivers|'
    'robots|satellites|sharks|sleep|soil|solar panels|stars|statistics|steam engines|sugar|tea|the brain|the heart|'
    'time zones|trains|trees|triangles|tsunamis|vitamins|wheat|whales|wine|wolves|writing a novel|the Silk Road|'
    'ancient Egypt|the Renaissance|'
    'cold water swimming|a lost dog|a clever fox|a small village|a broken clock|an old sailor|a city in the clouds|'
    'a birthday party|a difficult exam|a new neighbour|first aid|home gardening|remote work|online privacy').split('|')
FORMS = (
    'Explain {} in simple terms.|Write a short story about {}.|Give me five facts about {}.|Write a poem about {}.|'
    'What are common mistakes people make with {}?|Write a list of ten questions about {}.|'
    'Summarise what is known about {} in one paragraph.|Write an essay about {}.|Compare {} with something similar.|'
    'Write a dialogue where two people talk about {}.|Give step by step instructions related to {}.|'
    'What should a beginner know about {}?|Write a news article about {}.|Write a formal letter about {}.|'
    'Create a quiz about {} with answers.|How has {} changed over time?|Why is {} important?|'
    'Write a short speech about {}.|Make a table about {}.|Tell me a joke about {}.|Describe {} to an expert.|'
    'What are the pros and cons of {}?|Write a diary entry that mentions {}.|'
    'Give a definition of {} and an example.').split('|')
CODE = (
    'Write a Python function that {}.|Write a JavaScript function that {}.|Write a C program that {}.|'
    'Explain and write code that {}.|Write a unit test for a function that {}.|Write a Bash script that {}.|'
    'Write a Java class that {}.').split('|')
TASKS = (
    'sorts a list of numbers|counts the words in a file|computes the factorial of n|finds the largest number in a list|'
    'reads a CSV file|merges two dictionaries|validates an email address|converts Celsius to Fahrenheit|'
    'prints the Fibonacci sequence|removes duplicates|implements a stack|implements a binary search|parses JSON|'
    'computes the average of a column|checks for palindromes|simulates a dice roll|lists the files in a folder|'
    'computes the greatest common divisor|finds the most frequent letter|transposes a matrix|formats a date').split('|')
SUMS = (
    'What is {a} + {b}?|What is {a} * {c}?|Solve: {c}x + {d} = {b}.|What is {d}% of {a}?|Write {a} in words.|'
    'A shop sells {c} apples for {d} euros. How much do {a} apples cost?|List the first {c} multiples of {d}.|'
    'A train travels {a} km in {c} hours. What is its average speed?').split('|')
OTHERS = [
    ('Spiegami {} in modo semplice.|Scrivi una breve storia su {}.|Dammi cinque curiosità su {}.|'
     'Scrivi una poesia su {}.|Quali sono i vantaggi di {}?|Riassumi in un paragrafo {}.',
     'il mare|la fotosintesi|la scuola|il caffè|la musica|i vulcani|la storia di Roma|il calcio|la cucina|i treni'),
    ('Explique {} simplement.|Écris une courte histoire sur {}.|Donne-moi cinq faits sur {}.|Écris un poème sur {}.',
     "la mer|la photosynthèse|l'école|le café|la musique|les volcans|la Révolution|le football|la cuisine|la lune"),
    ('Explica {} de forma sencilla.|Escribe un cuento corto sobre {}.|Dame cinco datos sobre {}.|Resume {}.',
     'el mar|la fotosíntesis|la escuela|el café|la música|los volcanes|la historia de España|el fútbol|la luna'),
    ('Erkläre {} in einfachen Worten.|Schreibe eine kurze Geschichte über {}.|Nenne fünf Fakten über {}.',
     'das Meer|die Photosynthese|die Schule|Kaffee|Musik|Vulkane|Fußball|das Kochen|Züge|die Berge|den Mond'),
    ('Explique {} de forma simples.|Escreva uma história curta sobre {}.|Dê cinco fatos sobre {}.',
     'o mar|a fotossíntese|a escola|o café|a música|os vulcões|a história de Lisboa|o futebol|a cozinha|a lua'),
    ('Vertel me iets over {}.|Opowiedz mi o {}.|Расскажи мне о {}.|{} について教えてください。|请告诉我关于{}的信息。|'
     'Berätta om {}.|احكي لي عن {}.|{} के बारे में बताओ।',
     'Roma|Paris|music|2024|Einstein|Afrika|football|Python|Mozart|Tokyo|pizza')]

BOOKS_OUT = 'emma', 'moby', 'alice', 'ball'
LANGUAGES_OUT = ('Italian', 'French', 'Spanish', 'German', 'Portug', 'Polish', 'Turk', 'Greek', 'Russian', 'Japan',
                 'Hungar', 'Swah', 'Finn')
FREQUENT = ('English', 'Dutch', 'Danish', 'Swedish', 'Norwegian_', 'Catalan', 'Romanian_', 'Czech_Cesky-UTF8',
            'Ukrainian-UTF8', 'Chinese_Mandarin-UTF8', 'Korean', 'Hindi-UTF8', 'Vietnamese-UTF8', 'Indonesian',
            'Croatian', 'Hebrew_Ivrit-UTF8', 'Bulgarian_Balgarski-UTF8', 'Slovak', 'Latin_Latina-Latin1',
            'Esperanto-UTF8', 'Galician', 'Serbian_Srpski-UTF8', 'Bengali', 'Farsi_Persian-UTF8')


def question():
    kind = R.random()
    if kind < .5:
        return R.choice(FORMS).format(R.choice(TOPICS))
    if kind < .64:
        return R.choice(CODE).format(R.choice(TASKS))
    if kind < .72:
        return R.choice(SUMS).format(a=R.randint(10, 999), b=R.randint(10, 999), c=R.randint(2, 12), d=R.randint(2, 25))
    forms, topics = R.choice(OTHERS[:1] + OTHERS)  # Italian twice as often
    return R.choice(forms.split('|')).format(R.choice(topics.split('|')))


def pieces(text, count, size=WINDOW):
    """`count` pieces from random places of a text."""
    return [text[a:a + size] for a in (R.randrange(max(1, len(text) - size)) for _ in range(count))]


def books(path):
    with ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith('.txt') and not any(k in n for k in BOOKS_OUT)]
        return [p for n in names for p in pieces(z.read(n).decode('latin1'), 24)]


def languages(path):
    out = []
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            short = name.split('/')[-1]
            code = next((c for c in ('UTF8', 'Latin1', 'Latin2') if c in short), None)
            if not code or any(short.startswith(x) or x in short for x in LANGUAGES_OUT):
                continue
            try:
                text = z.read(name).decode(code)
            except UnicodeDecodeError:
                continue
            out += pieces(text, 5 if short.startswith(FREQUENT) else R.random() < .35, WINDOW // 2)
    return out


def code():
    library = sysconfig.get_paths()['stdlib']
    files = sorted(glob.glob(library + '/*.py') + glob.glob(library + '/*/*.py'))
    files = [f for f in files if 'site-packages' not in f and 'statistics' not in f and Path(f).stat().st_size > 3000]
    return [p for f in R.sample(files, 200) for p in pieces(Path(f).read_text(errors='replace'), 1, 800)]


def data(count):
    word = lambda: R.choice(TOPICS).split()[-1]
    day = lambda: f'2024-{R.randint(1, 12):02}-{R.randint(1, 28):02}'
    n = 7
    makers = [
        lambda: '\n'.join(f'{i} + {n} = {i + n}' for i in range(R.randint(0, 50), 200)),
        lambda: '\n'.join(f'{i} x {i + n} = {i * (i + n)}' for i in range(200)),
        lambda: json.dumps([dict(name=word(), id=i, price=round(R.random() * 100, 2), tags=[word(), word()])
                            for i in range(60)], indent=R.choice([None, 2])),
        lambda: 'date,item,quantity,total\n' + '\n'.join(
            f'{day()},{word()},{R.randint(1, 30)},{R.random() * 500:.2f}' for _ in range(90)),
        lambda: '\n'.join(f'{day()} {R.randint(0, 23):02}:{R.randint(0, 59):02} [{R.choice(["INFO", "ERROR"])}] '
                          f'worker-{R.randint(1, 9)}: {word()} took {R.randint(1, 900)} ms' for _ in range(80)),
        lambda: '<html>\n<body>\n<ul>\n' + '\n'.join(
            f'  <li class="{word()}"><a href="/{word()}/{i}">{word()} {i}</a></li>' for i in range(80)),
        lambda: '| name | value | note |\n|---|---|---|\n' + '\n'.join(
            f'| {word()} | {R.randint(1, 9999)} | {word()} {word()} |' for _ in range(80)),
        lambda: ''.join(f'{i}. {word().capitalize()} {word()}\n' for i in range(1, 140))]
    out = []
    for i in range(count):
        n = R.randint(2, 60)
        out.append(makers[i % len(makers)]()[:WINDOW // 2])
    return out


def main(gutenberg, udhr, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    texts = dict(books=books(gutenberg), languages=languages(udhr), code=code(), data=data(110))
    for name, parts in texts.items():
        R.shuffle(parts)
        (out / f'{name}.txt').write_text('\n\n'.join(parts))
    (out / 'questions').write_text('\n'.join(question() for _ in range(4000)) + '\n')
    print({k: len(v) for k, v in texts.items()})


if __name__ == '__main__':
    main(*sys.argv[1:])
