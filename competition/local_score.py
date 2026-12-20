from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
from strict import fit,topics,folds,X,y,G,N,tr,enc,norm,ba,np,pd,LinearSVC,TfidfVectorizer
root=Path('fusion/local_score')
root.mkdir(exist_ok=True,parents=True)
models=['deberta-v3-small','roberta-base','all-MiniLM-L6-v2']
Z=[np.load('qa/'+m+'.features.npy')[:N] for m in models]
assert all(len(a)==N and np.isfinite(a).all() for a in Z)
summary=[]
for seed in (42,2026):
 oof=tr[['id','prompt_id','model']].copy()
 seen=np.zeros(N,int)
 for k,(a,b) in enumerate(folds(seed)):
  assert not set(G[a])&set(G[b])
  seen[b]+=1
  oof.loc[b,'fold']=k
  vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=90000,sublinear_tf=True,lowercase=False,dtype=np.float32)
  train=vec.fit_transform(X[a])
  raw=norm(LinearSVC(C=2,random_state=seed).fit(train,y[a]).decision_function(vec.transform(X[b])))
  ids=topics(X[b])
  pairs=[fit(z,a,b,ids) for z in Z]
  plain=np.mean([p[0] for p in pairs],0)
  local=np.mean([p[1] for p in pairs],0)
  for key,score in dict(chars=raw,deberta=pairs[0][0],blend=plain+.35*raw,centered=.45*plain+.55*local+.35*raw).items():
   oof.loc[b,key]=enc.inverse_transform(score.argmax(1))
  print(seed,k,flush=True)
 assert (seen==1).all() and not oof.isna().any().any()
 path=root/f'oof_{seed}.csv'
 oof.to_csv(path,index=False)
 d=pd.read_csv(path,dtype={'id':str})
 assert d.groupby('prompt_id').fold.nunique().max()==1 and d.id.tolist()==tr.id.astype(str).tolist()
 for key in d.columns[4:]:
  acc=ba(d.model,d[key])
  assert abs(acc-(d.model==d[key]).groupby(d.model).mean().mean())<1e-10
  summary.append([seed,key,acc])
 c=pd.crosstab(d.model,d.centered).reindex(index=enc.classes_,columns=enc.classes_,fill_value=0)
 c.to_csv(root/f'confusion_{seed}.csv')
res=pd.DataFrame(summary,columns=['seed','method','balanced_accuracy'])
res.to_csv(root/'scores.csv',index=False)
print(res.pivot(index='method',columns='seed',values='balanced_accuracy'))
