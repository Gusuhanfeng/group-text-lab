from fit28 import *
from tokenizers import Tokenizer
T=Path('fusion/local31')
n=np.array([min(len(r.ids)+1,384) for r in Tokenizer.from_file('qa/qwen3token.json').encode_batch(X[:N].tolist(),add_special_tokens=False)])
group=pd.factorize(G)[0]
def build(seed):
 out=[]
 for k in range(5):
  r=load(T/f'rows{seed}_{k}.npy')
  ix,a,c=r[:,[0,2,3]].astype(int).T
  valid=(r[:,6]>0)&(fam[a]==fam[c])&np.isin(fam[a],['gemini','claude'])
  with load(f'fusion/nested18/{seed}/{k}.npz') as z:train=z['train']
  assert not set(G[train])&set(G[ix])
  H=np.zeros((len(ix),9))
  for i,j in itertools.combinations(range(18),2):
   sel=valid&(np.minimum(a,c)==i)&(np.maximum(a,c)==j)
   if not sel.any():continue
   l,h=[train[y[train]==u] for u in [i,j]]
   _,li,hi=np.intersect1d(G[l],G[h],return_indices=True)
   l,h=l[li],h[hi]
   assert len(l)>=110
   x=np.c_[(ll[:,j]-ll[:,i])*np.sqrt(n),ll[:,[i,j]].mean(1),np.log(n),ss[:,j]-ss[:,i],q[:,j]-q[:,i],native[:,j]-native[:,i]]
   for d,(width,pair,shrink) in enumerate(itertools.product([3],[.5,0,.9],[.45,.1,.85])):
    v=x[:,:width];u,w=v[l],v[h]
    cov=(1-pair)*(np.cov(u.T)+np.cov(w.T))/2+pair*np.cov((u-w).T)/2
    coef=np.linalg.solve((1-shrink)*cov+shrink*np.diag(cov.diagonal())+np.eye(width)*1e-10,(w-u).mean(0))
    H[sel,d]=np.clip((v[ix[sel]]-(w+u).mean(0)/2)@coef,-8,8)*np.sign(c[sel]-a[sel])
  out.append(np.c_[r,valid,H])
 return np.concatenate(out)

def scan(seed,frozen=None):
 data=build(seed);out={};contrib={}
 for cid in range(21):
  r=data[data[:,8]==cid]
  ix,a,c=r[:,[0,2,3]].astype(int).T
  gap,v=r[:,4:6].T
  same=r[:,9]>0
  rep=r[:,7].astype(int)
  scene=rep%4+4*(rep>=12)
  w=r[:,1]/120
  assert abs(w.sum()-1)<1e-6
  if cid==0:
   ref=np.where(gap<.44*np.where(same&(abs(gap-.44*v)<=.35),r[:,10],v),c,a)
   baseline=(ref==y[ix]).astype(float);initial=ix.copy()
  assert np.array_equal(ix,initial)
  mask=(v!=0)|same;code=group[ix]*8+scene
  basepart=np.bincount(code,weights=w*((a==y[ix])*1.-baseline),minlength=1200)
  weight=w[mask]*((c[mask]==y[ix[mask]])*1.-(a[mask]==y[ix[mask]]))
  gg=gap[mask];vv=v[mask];rr=r[mask,10:];cc=code[mask]
  for wt,cut in itertools.product([.2,.26,.32,.38,.44,.48],[.15,.25,.35,.5]):
   margin=gg-wt*vv;close=same[mask]&(abs(margin)<=cut)
   fixed=basepart+np.bincount(cc,weights=weight*((margin<0)&~close),minlength=1200)
   for d in range(9):
    key=f'{cid}_{wt}_{cut}_{d}'
    if frozen is not None and key not in frozen:continue
    gain=(fixed+np.bincount(cc[close],weights=weight[close]*(wt*rr[close,d]>gg[close]),minlength=1200)).reshape(150,8)
    out[key]=np.r_[gain.sum(),gain.sum(0)*8]
    contrib[key]=gain.sum(1)
 df=pd.DataFrame.from_dict(out,orient='index',columns=['gain']+list('abcdefgh'))
 assert abs(df.loc['0_0.44_0.35_0','gain'])<1e-8
 df.to_csv(T/f'scan{seed}.csv')
 np.savez(T/f'parts{seed}',**contrib)
 return df,contrib
a,p=scan(18031)
dyn=a[[int(i.split('_')[0])>=5 for i in a.index]]
keys=set(['0_0.44_0.35_0','1_0.44_0.35_5','2_0.2_0.35_0'])
for f in [a,dyn,dyn.loc[dyn.index.str.endswith('_0.44_0.35_5')]]:
 keys.update([f.gain.idxmax(),f.iloc[:,1:].min(axis=1).idxmax()])
(T/'freeze.json').write_text(json.dumps(sorted(keys)))
b,h=scan(18079,keys)
bs=np.random.default_rng(986).multinomial(150,np.ones(150)/150,10000)
b['screen']=a.gain;b['worst1']=a.iloc[:,1:].min(axis=1)
b['worst2']=b.iloc[:,1:9].min(axis=1)
for m,x in enumerate([p,h]):
 b[f'lo{m+1}'],b[f'hi{m+1}']=np.quantile(bs@np.array([x[key] for key in b.index]).T,[.025,.975],axis=0)
b.to_csv(T/'check.csv');print(b[['screen','gain','worst1','worst2','lo1','lo2']].round(6).to_string())
