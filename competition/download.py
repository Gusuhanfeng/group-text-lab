from concurrent.futures import ThreadPoolExecutor
import requests,pathlib,time
root=pathlib.Path('weights')
def get(m):
 p=root/m.split('/')[-1];p.mkdir(parents=True,exist_ok=True)
 files=[x['rfilename'] for x in requests.get('https://huggingface.co/api/models/'+m,timeout=25).json()['siblings']]
 print(m,files[:20],flush=True)
 for f in ['config.json','tokenizer_config.json','tokenizer.json','spm.model','vocab.json','vocab.txt','merges.txt','special_tokens_map.json','model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin']:
  if f not in files or (p/f).exists():continue
  for i in range(3):
   try:
    with requests.get('https://huggingface.co/'+m+'/resolve/main/'+f+'?download=true&n='+str(time.time()),timeout=60,stream=True) as r:
     if r.status_code!=200:raise ValueError(r.status_code)
     with open(p/(f+'.part'),'wb') as o:
      for chunk in r.iter_content(524288):o.write(chunk)
    (p/(f+'.part')).rename(p/f);print(m,f,(p/f).stat().st_size,flush=True);break
   except Exception as e:print(m,f,type(e),str(e)[:35],flush=True)
list(ThreadPoolExecutor(3).map(get,['microsoft/deberta-v3-small','FacebookAI/roberta-base','sentence-transformers/all-MiniLM-L6-v2']))
