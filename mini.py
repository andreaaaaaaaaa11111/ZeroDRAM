"""A model with only the first layers of another one, for tests. python mini.py MODEL FOLDER LAYERS"""
import json
import os
import sys

model, folder, layers = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(folder, exist_ok=True)
for f in os.listdir(model):
    if os.path.isfile(f'{model}/{f}') and f != 'config.json' and not os.path.exists(f'{folder}/{f}'):
        os.symlink(os.path.abspath(f'{model}/{f}'), f'{folder}/{f}')
c = json.load(open(f'{model}/config.json'))
c['num_hidden_layers'] = layers
json.dump(c, open(f'{folder}/config.json', 'w'))
