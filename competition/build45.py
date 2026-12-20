from pathlib import Path
s=Path('overnight41.py').read_text(encoding='utf-8-sig').replace('local41','local45')
s=s.replace('odds=[.03,.1,.3,1.,3.]',"""import json
R.mkdir(exist_ok=True)
coef,bias=json.loads(Path('fusion/local43/parameters.json').read_text())
odds=['V6','top8','top17','cut05','cut25','cut50','mutual12','capMass','lexical']
""")
s=s.replace('models=[calibrate(seed,k)[0] for k in range(5)]','').replace('zeros((6,150))','zeros((1+len(odds),150))')
s=s.replace('range(48)','range(24)').replace('[10,25,50]','[50,100,150]').replace('ids=rng.choice(hold,nt,replace=False)','ids=np.r_[hold,rng.choice(np.setdiff1d(np.arange(150),hold),nt-50,replace=False)]')
s=s.replace('t=y[ix];w=1/(np.count_nonzero(np.bincount(t))*np.bincount(t)[t])',"""t=y[ix];evalrow=np.isin(group[ix],hold)
  cnt=np.bincount(t[evalrow],minlength=18)
  w=evalrow/(np.count_nonzero(cnt)*cnt[t].clip(1))""")
s=s[:s.index('  logits=np.zeros')]+"""  logits=x@coef+bias
  prob=softmax(B/.9,1)
  T=np.zeros_like(cos,dtype=float)
  T[u,v]=expit(logits)
  Z=[B+basic,B]
  def add(weight):
   a,b=np.where(weight>0)
   total=np.zeros_like(B)
   for start in range(0,len(a),32768):
    l,r=a[start:start+32768],b[start:start+32768]
    np.add.at(total,l,np.log1p(-(weight[l,r,None]*prob[r]).clip(0,.9999)))
   Z.append(B+.65*np.maximum(total*1.7,-6)+.35*basic)
  add(T)
  def topk(k):
   return T>=np.partition(T,-k,axis=1)[:,[-k]]
  for k in [8,17]:add(T*topk(k))
  for cutoff in [.05,.25,.5]:add(T*(T>=cutoff))
  mutual=topk(12)
  add(T*mutual*mutual.T)
  add(T/np.maximum(1,T.sum(1,keepdims=True)/12))
  add(T*(sim>.05))
"""+s[s.index('  Z=np.stack'):]
s=s.replace('ThreadPoolExecutor(5)','ThreadPoolExecutor(3)').replace('  for i,o in enumerate(odds,1):','  for i,o in enumerate(odds,1):').replace('results.append([nt,o,d.mean()',"""delta=x-a[:,1]
   interval=np.quantile(((delta@bs.T)/(m@bs.T)).mean(0),[.025,.975])
   results.append([nt,o,(delta.sum(1)/m.sum(1)).mean(),*interval,d.mean()""").replace("'topics','odds','vsV4'","'topics','rule','vsV6','deltaLo','deltaHi','vsV4'")
s=s.replace(' results=[]',' if datetime.now()>=deadline:raise SystemExit\n results=[]')
compile(s,'overnight45.py','exec')
Path('overnight45.py').write_text(s,encoding='utf8')
