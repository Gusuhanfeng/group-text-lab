from overnight40 import *
import json
root=Path('fusion/local43')
models=[calibrate(*job)[0] for job in jobs]
coef=np.mean([m.coef_[0] for m in models],0).tolist()
bias=float(np.mean([m.intercept_[0] for m in models]))
print(coef,bias)
(root/'parameters.json').write_text(json.dumps([coef,bias]))
n=json.loads(Path('fusion/local38/Enhanced38.ipynb').read_text('utf8'))
c=n['cells'][48]
s=''.join(c['source'])
func=Path('calibrated40.py').read_text(encoding='utf-8-sig')+f"""
def weighted37(z,g,emb,tf,baseline,block=128):
    assert len(g)==len(emb) and np.isfinite(emb).all()
    return calibrated40(z,emb,tf,baseline,{coef},{bias},block)
"""
s=s[:s.index('def weighted37')]+func+s[s.index('def correct33'):]
c['source']=s.splitlines(True)
c=n['cells'][54];s=''.join(c['source']).replace('ENHANCED38','CALIBRATED43')
c['source']=s.splitlines(True)
for c in n['cells']:
 if c['cell_type']=='code':
  s=''.join(c['source']);compile(s.split('\n',1)[1] if s.startswith('%%') else s,'check','exec')
(root/'Calibrated43.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
print('compiled')
