from concurrent.futures import ThreadPoolExecutor
import requests,pathlib,time
root=pathlib.Path('weights')
def grab(m):
 p=root/m.split('/')[-1]
 for f in ['tokenizer.json','onnx/model_quint8_avx2.onnx' if 'MiniLM' in m else 'onnx/model_quantized.onnx']:
  target=p/f.split('/')[-1]
  if target.exists():continue
  r=requests.get('https://huggingface.co/'+m+'/resolve/main/'+f+'?download=true',timeout=120)
  print(m,f,r.status_code,len(r.content),flush=True)
  if r.ok:target.write_bytes(r.content)
list(ThreadPoolExecutor(3).map(grab,['onnx-community/deberta-v3-small','Xenova/roberta-base','sentence-transformers/all-MiniLM-L6-v2']))
