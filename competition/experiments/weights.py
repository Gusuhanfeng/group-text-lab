from huggingface_hub import snapshot_download
from pathlib import Path
Path('qa').mkdir(exist_ok=True)
for repo in ['microsoft/deberta-v3-small','FacebookAI/roberta-base','sentence-transformers/all-MiniLM-L6-v2']:
    snapshot_download(repo,local_dir='weights/'+repo.split('/')[-1],allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','spm.model','vocab.json','merges.txt','vocab.txt','pytorch_model.bin' if 'deberta' in repo else 'model.safetensors'])
snapshot_download('onnx-community/deberta-v3-small',local_dir='weights/deberta-v3-small',allow_patterns=['tokenizer.json'])
