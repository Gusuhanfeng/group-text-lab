from pathlib import Path
import ast,json,hashlib
nb=json.loads(Path('v21_guarded.ipynb').read_text(encoding='utf8'))
c=nb['cells']
def change(i,a,b):
 s=''.join(c[i]['source']);assert s.count(a)==1
 c[i]['source']=s.replace(a,b).splitlines(True)
helper=Path('external25.py').read_text().split('if __name__')[0]+'''
from pathlib import Path
from prompt_dp import distinct_marginals
def get26(texts,labels):
 import hashlib
 paths=list(Path('/kaggle/input').glob('**/weights25.npz'))
 assert len(paths)==1,paths
 assert hashlib.sha256(paths[0].read_bytes()).hexdigest()=='DIGEST'
 return external25(texts,labels,paths[0])
def early26(raw,ext,g,w):
 from scipy.special import log_softmax
 z=raw+w*ext
 p=log_softmax(z,axis=1)
 for group in np.unique(g):
  ix=np.flatnonzero(g==group)
  if 2<=len(ix)<=18:
   p[ix]=np.log(distinct_marginals(z[ix]).clip(1e-20))
 return p
def fuse26(raw,ext,g,w):
 # Transfer only the difference induced by the new evidence to the existing V2 posterior.
 return raw+early26(raw,ext,g,w)-early26(raw,ext,g,0.)
'''.replace('DIGEST',hashlib.sha256(Path('fusion/local25/weights25.npz').read_bytes()).hexdigest())
change(21,'P = blend(LP)','''P = blend(LP)
from external26 import get26,fuse26
from scipy.special import softmax
ext26=get26(test.text.tolist(),LABELS)
P26=softmax(fuse26(np.log(P.clip(1e-20)),ext26,Gte,.35),axis=1)
assert np.isfinite(P26).all()
log("V26 external before group adjustment",int((P26.argmax(1)!=P.argmax(1)).sum()))
P=P26''')
s=Path('valid23.py').read_text().split('            logits=log_softmax')[0].replace('import duel_apply as duel, atlas_rules as rules, fusion23 as fusion','import duel_apply as duel, atlas_rules as rules\n    from external26 import get26,fuse26,early26\n    from sklearn.feature_extraction.text import TfidfVectorizer').replace('    metrics=[]','    metrics=[]\n    ext=get26(tr.text.tolist(),labels)\n    print("EXT26",ext.shape,balanced_accuracy_score(y,ext.argmax(1)),flush=True)')
s+='''
            raw=.65*(lp[keep]+.5*deb[keep])
            base=early26(raw,ext[ix],g,0.)
            for w in (0.,.15,.35,.60):
                for branch,logits in [('early',early26(raw,ext[ix],g,w)),('delta',fuse26(base,ext[ix],g,w))]:
                    if not w:assert np.allclose(logits,base)
                    cur=logits.argmax(1);locked=np.zeros(len(ix),bool)
                    rows,pairs,gaps=rules.request(frame,logits,cur,locked,labels,True)
                    vals=ll[ix[rows,None],pairs]
                    votes=rules.compare(moments,pairs,lengths[ix[rows]],vals)
                    old=rules.WEIGHT*votes>gaps
                    new=choose(tr.iloc[a].reset_index(drop=True),ll[a],y[a],lengths[a],labels,pairs,gaps,lengths[ix[rows]],vals,votes)
                    if (new!=old).sum()<=len(ix)//100:old=new
                    cur[rows]=pairs[np.arange(len(rows)),old.astype(int)]
                    metrics.append([fold,scenario,w,branch,balanced_accuracy_score(y[ix],cur)])
        print("V26 fold",fold,flush=True)
    res=pd.DataFrame(metrics,columns=['fold','scene','weight','branch','score'])
    res['gain']=res.score-res.groupby(['fold','scene','branch']).score.transform('first')
    res.to_csv('validation26.csv',index=False)
    assert len(res)==120 and np.isfinite(res.score).all()
    print('V26_REPORT',res.groupby(['branch','weight']).gain.agg(['mean','min',lambda x:(x>0).sum()]).round(6).to_dict(),flush=True)
    print('V26_SCENES',res.query("branch=='delta' and weight==0.35").groupby('scene').gain.mean().to_dict(),flush=True)
'''
change(47,"    print('Checkpoint restore OK',len(validate_submission(OUT)))","    print('Checkpoint restore OK',len(validate_submission(OUT)))\n"+s)
c.insert(21,dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=('%%writefile external26.py\n'+helper).splitlines(True),id='external26'))
c[1]['source']=['V26 external classification and prompt-marginal adjustment. Preview uses five grouped folds and DeBERTa plus archived ATLAS, without the hidden rerun. CC BY 4.0 training inputs:\n']+[l+'\n' for l in Path('fusion/local25/README.md').read_text(encoding='utf8').splitlines() if l.startswith('- https:')]
for z in c:
 if z['cell_type']=='code':
  s=''.join(z['source'])
  if s.startswith('%%writefile'):
   name,s=s.split('\n',1)
   if not name.endswith('.py'):continue
  ast.parse(s)
Path('NTL_V2_External26.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
