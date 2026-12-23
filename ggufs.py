"""Downloads GGUF files of a model for comparisons. python ggufs.py REPO FOLDER PART_OF_NAME ..."""
import concurrent.futures
import sys
import time

from huggingface_hub import hf_hub_download, list_repo_files

repo, folder, names = sys.argv[1], sys.argv[2], sys.argv[3:]
files = [f for n in names for f in list_repo_files(repo) if f.endswith(f'-{n}.gguf')]
t = time.time()


def get(f):
    hf_hub_download(repo, f, local_dir=folder)
    print(f'{time.time() - t:.0f} s {f}', flush=True)


with concurrent.futures.ThreadPoolExecutor(3) as pool:
    list(pool.map(get, files))
