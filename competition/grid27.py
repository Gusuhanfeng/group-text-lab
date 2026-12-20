from rapid17 import *
D=Path('fusion/local27')
skip=np.array([n.startswith(('glm-','gpt-','kimi-')) for n in names])
fam=np.array([n.split('-')[0] for n in names])
configs=list(itertools.product(['none','delta','wide','LoRA','residual','svc','deberta','atlas','qwen','mix'],[.06,.14,.23,.35,.5,.7],['all','siblings','open','agree'],[.28,.38,.44,.54,.65]))
configs=[c for c in configs if c[0]!='none' or c[1:3]==(.06,'all')]
params=pd.DataFrame(configs,columns=['signal','weight','gate','vote'])
params.to_csv(D/'params.csv',index=False)
def run(pair):
 seed,k=pair
 with load(D/f'fold{seed}_{k}.npz') as z:b,v,svc=z['b'],z['votes'],z['svc']
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:assert np.array_equal(z['ix'],b);deb,atlas=z['deb'],z['atlas']
 with load(f'fusion/local26/lora{seed}_{k}.npz') as z:assert np.array_equal(z['ix'],b);warm=norm(z['warm4'])
 with load('fusion/local26/largepred.npz') as z:wide=np.mean([norm(z[t][b]) for t in z.files],0)
 loc=np.full(N,-1);loc[b]=np.arange(len(b))
 ix=[];ps=[];ds=[];scene=[];ws=[];refs=[];rep=[]
 for f in sorted(Path('fusion/local25').glob(f'stress{seed}_{k}_*.npz')):
  with load(f) as z:i,p=z['ix'],z['p'];refs.extend(z['ref'])
  assert (loc[i]>=0).all()
  ix.extend(i);ps.extend(p);ds.extend(load(D/(f.stem+'.npy')));scene.extend([f.stem.split('_')[-1]]*len(i));rep.extend([int(f.stem.split('_')[-2])]*len(i))
  ws.extend(1/(18*np.bincount(y[i])[y[i]]))
 ix=np.array(ix);p=np.array(ps);d=np.array(ds);m=loc[ix];w=np.array(ws);j=np.arange(len(m));truth=y[ix]
 def pairvote(z):
  a=z.argmax(1);best=z[j,a].copy();z[j,a]=-np.inf;c=z.argmax(1);z[j,a]=best
  gap=best-z[j,c];vote=v[m,a,c];vote[(gap>=1.75)|skip[a]|skip[c]]=0
  return np.where(np.array([.28,.38,.44,.54,.65])[:,None]*vote>gap,c,a),a,c
 base,u,c=pairvote(p.copy());ref=base[2]
 sib=fam[u]==fam[c];op=~(skip[u]|skip[c])
 sig={'none':np.zeros_like(p),'delta':d/.35,'wide':wide[m],'LoRA':warm[m],'residual':d/.35-.45*svc[m],'svc':svc[m],'deberta':deb[m],'atlas':norm(atlas)[m],'qwen':norm(q[ix]),'mix':(warm[m]+wide[m])/2}
 res=[]
 for key,s in sig.items():
  for wt in ([.06] if key=='none' else [.06,.14,.23,.35,.5,.7]):
   pred,a,h=pairvote(p+wt*s)
   masks=[True,sib,op,(s[j,c]>s[j,u])&(v[m,u,c]>0)&op]
   for mask in masks[:1 if key=='none' else 4]:res.extend(np.where(mask,pred,base))
 r=np.array(res,dtype=np.uint8);assert len(r)==len(params) and np.array_equal(r[2],ref)
 assert np.isfinite(p).all() and np.isfinite(d).all() and np.isclose(w.sum(),30)
 np.savez(D/f'grid{seed}_{k}',ix=ix,w=w,pred=r,scene=scene,rep=rep,ref=ref,old=refs,u=u,c=c)
 log(seed,k,len(params),np.average(ref==truth,weights=w))
with ThreadPoolExecutor(3) as pool:list(pool.map(run,itertools.product([18031,18079],range(5))))
