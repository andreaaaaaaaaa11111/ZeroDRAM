"""Adds questions with four possible answers (MMLU) to the test texts. python mmlu.py MODEL IN.npz OUT.npz [rows]

A row holds questions with their answers, one after the other, so all but the first one come with examples. zlab.compare
counts how often the most likely letter is the right one."""
import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

import zlab

model, given, out = sys.argv[1:4]
rows = int(sys.argv[4]) if len(sys.argv) > 4 else 96
tok = AutoTokenizer.from_pretrained(model)
enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
word, colon, letters = zlab.EXAM
assert enc('Answer: A') == [word, colon, letters[0]] and [enc(' ' + x)[0] for x in 'ABCD'] == list(letters)
table = pq.read_table(hf_hub_download('cais/mmlu', 'all/test-00000-of-00001.parquet', repo_type='dataset')).to_pylist()
order = np.random.default_rng(0).permutation(len(table))
data = dict(np.load(given))
T = data['test'].shape[1]
new, row, asked = [], [], 0
START = enc('The following are multiple choice questions (with answers).\n\n')
for i in order:
    q = table[i]
    text = q['question'].strip() + ''.join(f'\n{x}. {c}' for x, c in zip('ABCD', q['choices']))
    piece = enc(text + f'\nAnswer: {"ABCD"[q["answer"]]}\n\n')
    if len(piece) > 400:
        continue
    if not row:
        row = list(START)
    if len(row) + len(piece) > T:
        new.append((row + piece)[:T])
        row = []
        if len(new) == rows:
            break
        continue
    row += piece
    asked += 1
new = np.array(new, data['test'].dtype)
data['test'] = np.concatenate([data['test'], new])
data['names'] = np.concatenate([data['names'], np.array(['mmlu'] * len(new))])
np.savez(out, **data)
print('questions', asked, 'rows', new.shape)
print(tok.decode(new[0, :300]))
