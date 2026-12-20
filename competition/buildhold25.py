from pathlib import Path
s=Path('eval25.py').read_text()
s=s[:s.index(' rec=[]')]+"""
 config=json.loads((out/'locks.json').read_text())
 labels=config['labels']
 chosen=[config['cfg'][j] for j in config['locks'][key]]
 for path in sorted(d.glob(f'stress{seed}_{key}_*.npz')):
  with load(path) as z:ix,g,p,ref,ot=[z[k] for k in ['ix','g','p','ref','pred']]
  ib=loc[ix];assert (ib>=0).all()
  t=y[ix];idx=np.arange(len(ix));w=1/(18*np.bincount(t)[t])
  u,v=np.argsort(-p,axis=1)[:,:2].T;gap=p[idx,u]-p[idx,v];size=np.bincount(g)[g]
"""+s[s.index('  features={}'):s.index('  cfg=list')]+"""
  votes=np.array([(ref==u)&(size<=sz)&(gap<th)&(gap<features[k]*alpha) for k,th,alpha,sz in chosen])
  branches=votes[:8]
  agree=(branches.sum(0)>=2)
  votes=np.vstack([votes,agree,agree&(branches[0]|branches[1]|branches[2]),(ot!=ref)|agree])
  cols=labels+['agree','core','otagree']
  count=votes.sum(1)
  votes[count>len(ix)*.02]=False
  pred=np.where(votes,v,ref)
  assert np.all((pred!=ref).mean(1)<=.02)
  np.savez(out/('new_'+path.name),ix=ix,ref=ref,pred=pred,cols=cols,count=count)
with ThreadPoolExecutor(3) as pool:list(pool.map(one,map(str,range(5))))
"""
Path('hold25.py').write_text(s)
