"""Downloads a model, or only its first layers. python get.py REPO FOLDER [layers]"""
import json
import sys
import time

from huggingface_hub import hf_hub_download, snapshot_download

repo, folder = sys.argv[1:3]
t = time.time()
if len(sys.argv) > 3:
    small = snapshot_download(repo, local_dir=folder, allow_patterns=['*.json', '*.txt', '*.jinja'])
    where = json.load(open(f'{folder}/model.safetensors.index.json'))['weight_map']
    n = int(sys.argv[3])
    files = {f for k, f in where.items() if not k.startswith('model.layers.') or int(k.split('.')[2]) < n}
    for f in sorted(files):
        hf_hub_download(repo, f, local_dir=folder)
        print(f, f'{time.time() - t:.0f} s', flush=True)
else:
    snapshot_download(repo, local_dir=folder, allow_patterns=['*.json', '*.txt', '*.jinja', '*.safetensors'], max_workers=16)
print(f'done in {time.time() - t:.0f} s')
