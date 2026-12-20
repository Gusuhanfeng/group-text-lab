from kernels import *
from pathlib import Path
import io,zipfile
d=Path('fusion/local26')
z=zipfile.ZipFile(d/'pool.zip')
flags='flag_kb_proxy flag_gemini37_routing_risk flag_near_train_prompt flag_train_prompt_regen flag_kb_proxy_after_ruling'.split()
e=pd.read_parquet(io.BytesIO(z.read('ntl_open_pool.parquet')),columns='text model n_words source_dataset source_license source_file w max_cos_train'.split()+flags)
print(len(e),e.source_license.value_counts().to_dict(),e[flags].sum().to_dict())
e=e[(~e[flags].fillna(True).astype(bool).any(axis=1))&e.n_words.between(40,250)&(e.max_cos_train<.65)&e.model.isin(enc.classes_)&(e.w>0)].dropna(subset=['text']).copy()
e['key']=e.text.str.lower().str.replace(r'\W','',regex=True)
e=e[~e.key.isin(tr.text.str.lower().str.replace(r'\W','',regex=True))].drop_duplicates('key')
print(len(e),e.model.value_counts().to_dict())
out=[]
for label,a in e.groupby('model'):
 n=10000 if label.startswith(('glm','gemini-3.7','gemini-3.8','claude-fable')) else 6000
 out.append(a.iloc[np.random.default_rng(26).choice(len(a),min(n,len(a)),replace=False,p=a.w.to_numpy(dtype=float)/a.w.to_numpy(dtype=float).sum())])
p=pd.concat(out).sample(frac=1,random_state=26)
print(len(p))
p.groupby(['source_dataset','source_file','source_license']).size().to_csv(d/'sources.csv')
p.model.value_counts().to_csv(d/'labels.csv')
p[['text','model']].to_csv(d/'large.csv',index=False)
