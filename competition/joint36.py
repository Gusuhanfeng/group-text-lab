from search35 import *
R=Path('fusion/local36');R.mkdir(exist_ok=True)
grid=list(itertools.product([.75,1.,1.25],[.8,1.,1.2,1.6,2.],[0,.35,.7,1.],[0,1,2,3]))
def worker(job):
 seed,k=job;h=heads(seed,k)
 for rep,folder in enumerate([T,T/'repeat']):
  for view in range(3):
   fn=f'{seed}_{k}_{view}.pkl'
   with open(folder/fn,'rb') as f: rows=pickle.load(f)
   with open(folder/('pred'+fn),'rb') as f: old=pickle.load(f)
   out=[]
   for d,(ids,wt,prev) in zip(rows,old):
    ix,w,g,B,z,delta,agree,cos,sim,allowed,votes=d.values()
    assert np.array_equal(ix,ids)
    ii=np.arange(len(ix));top=B.argmax(1);lock=skip[top]|(fam[z.argmax(1)]=='glm')
    same=g[:,None]==g
    mask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
    trust=np.clip((cos-.52)/.25,0,1)*np.clip((sim-.08)/.24,0,1)
    nearest=np.argsort(-trust,1)[:,:7]
    link=np.zeros_like(trust);link[ii[:,None],nearest]=1
    mutual=link*link.T*trust
    np.fill_diagonal(mutual,0)
    F=[mask*trust,mask*np.sqrt(trust),mask*mutual,mask*trust+mutual*(~same)*(trust>.7)]
    P=[]
    for temp in [.75,1.,1.25]:
     pr=np.log1p(-softmax(B/temp,1).clip(0,.9999))
     base=mask@pr
     A=np.stack([f@pr for f in F])
     for strength in [.8,1.,1.2,1.6,2.]:
      for mix in [0,.35,.7,1.]:
       P.extend(B+strength*np.maximum(-4.,(1-mix)*A+mix*base))
    Z=np.stack(P);t=Z.argmax(2)
    Z=np.where((lock|skip[t]|((top!=t)&~allowed[ii,t]))[:,:,None],B,Z)
    a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
    rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
    ok=allowed[ii,c]&(gap<1.75)&~skip[a]&~skip[c]
    v=votes[ii,a,c]*ok
    use=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*v)<=.35)
    p=np.where(gap<.44*np.where(use,h[ix,a,c,0],v),c,a)
    assert np.all(p[:,skip[top]]==top[skip[top]])
    out.append((ix,w,p.astype('uint8'),prev[[0,70,107,309]],agree,softmax(B,1).max(1),mask.sum(1),(mask*trust).max(1)))
   with open(R/f'{rep}_{fn}','wb') as f:pickle.dump(out,f)
 log(seed,k)
if __name__=='__main__':
 (R/'grid.json').write_text(json.dumps(grid))
 with ThreadPoolExecutor(6) as pool:list(pool.map(worker,jobs))
