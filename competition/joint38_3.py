from search35 import *
R=Path('fusion/local38');R.mkdir(exist_ok=True)
grid=list(itertools.product([.8,1.,1.2,1.45],[.75,1.,1.25,1.5,1.8],[0,.35,.7],[0,1,2,3]))
def worker(job):
 seed,k=job;h=heads(seed,k)
 for rep,folder in enumerate([R/'b3']):
  for view in range(1):
   fn=f'{seed}_{k}_{view}.pkl'
   with open(folder/fn,'rb') as f: rows=pickle.load(f)

   out=[]
   for d in rows:
    ix,w,g,B,z,delta,agree,cos,sim,allowed,votes=d.values()

    ii=np.arange(len(ix));top=B.argmax(1);lock=skip[top]|(fam[z.argmax(1)]=='glm')
    same=g[:,None]==g
    mask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
    trust=np.clip((cos-.50)/.24,0,1)
    lex=np.clip(sim/.22,0,1)
    near=(cos>.74)&(sim>.12)&~same
    F=[mask*trust,mask*(.6+.4*lex),mask*(trust+lex)/2,mask*trust+near*trust*lex]
    P=[B,B+np.maximum(mask@np.log1p(-softmax(B,1).clip(0,.9999)),-4)]
    for temp in [.8,1.,1.2,1.45]:
     pr=np.log1p(-softmax(B/temp,1).clip(0,.9999))
     base=mask@pr
     A=np.stack([f@pr for f in F])
     for strength in [.75,1.,1.25,1.5,1.8]:
      for mix in [0,.35,.7]:
       P.extend(B+strength*np.maximum(-4.,(1-mix)*A+mix*base))
    ref=P[177]
    P=[B,P[1],ref]
    for threshold in [.68,.72,.76,.80]:
     for cut in [.04,.10,.16]:
      cross=(cos>threshold)&(sim>cut)&~same
      for power in [.5,1.,2.]:
       A=(mask*trust+cross*trust*lex*power)@np.log1p(-softmax(B/1.2,1).clip(0,.9999))
       for scale in [1.35,1.8,2.15]:
        P.append(B+scale*np.maximum(-4.,.65*A+.35*(mask@np.log1p(-softmax(B/1.2,1).clip(0,.9999)))))
    Z=np.stack([P[0],P[1],P[2],P[19]]);t=Z.argmax(2)
    Z=np.where((lock|skip[t]|((top!=t)&~allowed[ii,t]))[:,:,None],B,Z)
    a,c=np.argsort(-Z,axis=-1)[:,:,:2].transpose(2,0,1)
    rr=np.arange(len(Z))[:,None];gap=Z[rr,ii,a]-Z[rr,ii,c]
    ok=allowed[ii,c]&(gap<1.75)&~skip[a]&~skip[c]
    v=votes[ii,a,c]*ok
    use=ok&(fam[a]==fam[c])&(a<9)&(abs(gap-.44*v)<=.35)
    p=np.where(gap<.44*np.where(use,h[ix,a,c,0],v),c,a)
    assert np.all(p[:,skip[top]]==top[skip[top]])
    out.append((ix,w,p.astype('uint8'),softmax(B,1).max(1),mask.sum(1),agree))
   with open(R/'b3'/('result'+fn),'wb') as f:pickle.dump(out,f)
 log(seed,k)
if __name__=='__main__':
 pass
 with ThreadPoolExecutor(6) as pool:list(pool.map(worker,jobs))
