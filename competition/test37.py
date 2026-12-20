from weighted37 import *
import pickle,pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
T=Path('fusion/local37')
e=normalize(np.load('fusion/test22/qwen.npz')['x'][:,:1024])
text=pd.read_csv('data/train.csv').text.values
for r in range(4):
 with open(T/f'b{r}/18031_0_0.pkl','rb') as f:rows=pickle.load(f)
 for d in rows[:5]:
  ix=d['ix'];g=d['g'];z=d['base']
  tf=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(text[ix])
  same=g[:,None]==g;mask=(same&~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
  cos=d['cos'];sim=d['sim']
  trust=np.clip((cos-.50)/.24,0,1)
  near=(cos>.74)&(sim>.12)&~same
  term=np.log1p(-softmax(z/1.2,1).clip(0,.9999))
  ref=z+1.8*np.maximum(-4.,(.65*(mask*trust+near*trust*np.clip(sim/.22,0,1))+.35*mask)@term)
  base=z+np.maximum(-4.,mask@np.log1p(-softmax(z,1).clip(0,.9999)))
  ref[(softmax(z,1).max(1)>.65)|(same.sum(1)>18)]=base[(softmax(z,1).max(1)>.65)|(same.sum(1)>18)]
  out=weighted37(z,g,e[ix],tf,base,41)
  assert np.allclose(out,ref,atol=2e-5) and np.array_equal(out.argmax(1),ref.argmax(1))
print('20 batches passed')
