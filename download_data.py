import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).parent
data = root / 'data'
model = root / 'model'
data.mkdir(exist_ok=True)
model.mkdir(exist_ok=True)
qe = 'https://huggingface.co/datasets/ailsntua/QEvasion/resolve/3afc18f0b582b3cfdb927822cff57ddc6e871f9c/data/'
qn = 'https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli/'
ml = 'https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/'
jobs = [(qe+f'{split}-00000-of-00001.parquet', data/f'qe_{split}.parquet') for split in ['train','test']]
jobs += [(qn+f'{split}-00000-of-00001.parquet', data/f'qn_{split}.parquet') for split in ['train','validation']]
jobs += [(ml+name,model/name) for name in ['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt']]

def get(job):
    url, path = job
    if path.exists() and path.stat().st_size > 0:
        return
    for attempt in range(3):
        try:
            tmp = path.with_suffix(path.suffix+'.part')
            with urllib.request.urlopen(url, timeout=100) as response, tmp.open('wb') as f:
                while chunk := response.read(1024*1024): f.write(chunk)
            tmp.replace(path)
            print(path.name, path.stat().st_size, flush=True)
            return
        except Exception as exc:
            print(path.name, attempt, str(exc), flush=True)
    raise RuntimeError(path)

with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(get,jobs))
