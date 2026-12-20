from pathlib import Path
c=Path('cache38_0.py').read_text(encoding='utf-8-sig')
s=Path('overnight46.py').read_text(encoding='utf8')
pre=c[:c.index('def run(job)')]+s[:s.index('def run(job)')].replace('local46','local47')
pre+="""
counts=[1,2,4,8,12,18]
def run(job):
 seed,k=job
 dest=R/f'{seed}_{k}.npz'
 if dest.exists():return
 hpair=heads(seed,k)
 view=0
"""
pre+=c[c.index(" with load(O/"):c.index(" rng=np.random")].replace('heads','hd').replace("D/f'hd","D/f'heads")
pre+="""
 rng=np.random.default_rng(477*seed+k)
 gain=np.zeros((len(counts),1+len(odds47),150))
 mass=np.zeros((len(counts),150))
 for slot,count in enumerate(counts):
  for rep in range(1 if count==18 else 18):
   if datetime.now()>=deadline:return
   m=np.concatenate([rng.permutation(np.where(G[b]==u)[0])[:count] for u in np.unique(G[b])])
   rng.shuffle(m);ix=b[m];t=y[ix]
   cnt=np.bincount(t,minlength=18)
   w=1/(np.count_nonzero(cnt)*cnt[t])
   assert len(ix)==len(np.unique(ix))
"""
pre=pre.replace("odds=['V6'","odds47=['V6'")
body=c[c.index('  T=Tfidf'):c.index('  mass=softmax')]
body=body[:body.index('  g=fcluster')]+"""  g=regroup(cos,.70)
"""+body[body.index('  p=log_softmax'):]
body+="""
  B=mix(.55)
  vvotes=votes[m]
  valid=allowed[ix]
"""
body+=s[s.index('  same=g'):s.index('  h=np.zeros_like(v)')].replace('votes[ii','vvotes[ii').replace('allowed[ii','valid[ii')
body+="""
  h=hpair[ix,a,c,0]
  p=np.where(gap<.44*np.where(use,h,v),c,a)
  dif=((p[1:]==t).astype(float)-(p[0]==t))*w
  gain[slot]+=np.stack([np.bincount(group[ix],v,minlength=150) for v in dif])
  mass[slot]+=np.bincount(group[ix],w,minlength=150)
"""
pre+='\n'.join(' '+l for l in body.splitlines())
pre+="""
  print(seed,k,count,flush=True)
 np.savez(dest,gain=gain,mass=mass)
if __name__=='__main__':
 with ThreadPoolExecutor(5) as pool:list(pool.map(run,jobs))
 if datetime.now()>=deadline:raise SystemExit
 a=[];b=[]
 for seed in [18031,18079]:
  data=[np.load(R/f'{seed}_{k}.npz') for k in range(5)]
  a.append(sum(z['gain'] for z in data));b.append(sum(z['mass'] for z in data))
 a=np.stack(a)[...,hold];b=np.stack(b)[...,hold]
 bs=np.random.default_rng(47).multinomial(50,np.ones(50)/50,10000)
 results=[]
 for j,count in enumerate(counts):
  m=b[:,j]
  for i,name in enumerate(odds47,1):
   x=a[:,j,i]
   def calc(g):
    return [(g.sum(1)/m.sum(1)).mean(),*np.quantile(((g@bs.T)/(m@bs.T)).mean(0),[.025,.975])]
   results.append([count,name,*calc(x),*calc(x-a[:,j,0]),*calc(x-a[:,j,1])])
 df=pd.DataFrame(results,columns=['answers','rule','vsV4','lo','hi','vsLP22','lpLo','lpHi','vsV6','v6Lo','v6Hi'])
 df.to_csv(R/'summary.csv',index=False)
 print(df[df.rule=='V6'])
"""
compile(pre,'overnight47.py','exec')
Path('overnight47.py').write_text(pre,encoding='utf8')
