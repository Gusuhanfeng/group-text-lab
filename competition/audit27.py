from kernels import *
D=Path('fusion/local27');par=pd.read_csv(D/'params.csv',keep_default_na=False)
ix0=par.query("signal=='delta' and weight==.35 and gate=='all' and vote==.44").index[0]
r=[];by=[];ab=[];cnt=[];diag=[]
for f in sorted(D.glob('grid*.npz')):
 with np.load(f) as z:
  ix,w,p,sc,ref,old,u,c=[z[k] for k in 'ix w pred scene ref old u c'.split()]
 t=y[ix];good=ref==t;diff=(p==t).astype(np.int8)-good;gain=diff*w
 r.append(gain.sum(1)/30);cnt.append([(diff>0).sum(1),(diff<0).sum(1),(p!=ref).sum(1)])
 by.append(np.stack([gain[:,sc==k].sum(1)/5 for k in np.unique(sc)]))
 a=p[ix0]
 for name,mask in [('all',np.ones(len(ix),bool)),('protected',ref!=u),('other',ref==u)]:
  diag.append([f.stem,name,mask.sum(),(mask&(a!=ref)).sum(),(mask&(a==t)&~good).sum(),(mask&(a!=t)&good).sum(),gain[ix0,mask].sum()/30])
 ab.append(pd.DataFrame(dict(id=ix,g=G[ix],truth=enc.classes_[t],score=good,w=w,gain=gain[ix0],change=a!=ref)))
r=np.stack(r);by=np.stack(by);cnt=np.sum(cnt,0)
np.save(D/'scores.npy',r)
par['dev']=r[:5].mean(0);par['check']=r[5:].mean(0);par['mean']=r.mean(0);par['wins']=(r>1e-10).sum(0);par['worst_scene']=by.mean(0).min(0)
for key,h in zip(['fix','lost','changes'],cnt):par[key]=h
par.to_csv(D/'results.csv',index=False)
pick=par.groupby('signal').dev.idxmax()
print(par.loc[pick].sort_values('dev',ascending=False).round(5).to_string(index=True))
print('delta',par.loc[ix0].to_list())
a=pd.concat(ab);print('base',np.average(a.score,weights=a.w))
b=pd.DataFrame(diag,columns='fold type rows changes fixed lost gain'.split());print(b.groupby('type').sum(numeric_only=True));b.to_csv(D/'diag.csv',index=False)
print(a.groupby('truth').gain.sum().sort_values()/300)
