from pathlib import Path
import json
T=Path('fusion/local33')
nb=json.loads(Path('fusion/local31/LP22.ipynb').read_text('utf8'))
def edit(i,a,b):
 s=''.join(nb['cells'][i]['source']);assert s.count(a)==1,a
 nb['cells'][i]['source']=s.replace(a,b).splitlines(True)
edit(19,'\nLP = {}','\nnp.savez("/kaggle/temp/joint33.npz", ids=test.id.to_numpy(dtype=str), groups=np.asarray(Gte,dtype=np.int64))\nLP = {}')
helper=Path('fusion/local32/adjust.py').read_text(encoding='utf-8-sig').split('if __name__')[0]+'''
def correct33(frame,labels,z,current,locked,cache,allow):
    with np.load(cache,allow_pickle=False) as d:
        assert d["ids"].tolist()==frame.id.tolist() and frame.id.is_unique
        g=d["groups"]
    h=adjust(z,g)
    protected=np.array([x.startswith(("glm-","gpt-","kimi-")) for x in labels])
    first=z.argmax(1);new=h.argmax(1)
    use=~locked & (first==current) & ~protected[first] & ~protected[new]
    for i in np.flatnonzero(use & (first!=new)):
        if not allow(labels[new[i]],frame.text.iloc[i]):use[i]=False
    result=np.where(use[:,None],h,z)
    pred=np.where(use,new,current)
    assert np.array_equal(pred[locked],current[locked]) and np.isfinite(result).all()
    print("JOINT33",len(g),len(np.unique(g)),int(use.sum()),int((pred!=current).sum()),flush=True)
    return result,pred
'''
(T/'joint33.py').write_text(helper)
edit(48,'PAIR_FUSION = True',helper+'\nPAIR_FUSION = True')
edit(48,'    rows, pairs, gap = rules.request','''    try:
        logits,current=correct33(frame,labels,logits,current,locked,"/kaggle/temp/joint33.npz",kimi_plan.can_write)
    except Exception as exc:
        print("JOINT33 skipped",repr(exc),flush=True)
    rows, pairs, gap = rules.request''')
edit(54,"tr28.groupby('model',group_keys=False).sample(n=5,random_state=28)","tr28[tr28.prompt_id.isin(tr28.groupby('prompt_id').size().loc[lambda x:x==18].index[:5])]")
edit(54,"    assert hashlib.sha256",'''    from duel_apply import correct33
    import kimi_plan,atlas_rules
    from prompt_groups import capped_agglo
    from sklearn.feature_extraction.text import TfidfVectorizer
    tf=TfidfVectorizer(sublinear_tf=True,stop_words='english').fit_transform(q28.text)
    g=capped_agglo((tf@tf.T).toarray(),18,.20)
    cache=work/'joint.npz'
    np.savez(cache,ids=q28.id.to_numpy(dtype=str),groups=g)
    lock=np.arange(len(lp))%11==0
    scores,pred=correct33(q28,sorted(lbl),2.2*lp,lp.argmax(1),lock,cache,kimi_plan.can_write)
    rows,prs,gaps=atlas_rules.request(q28,scores,pred,lock,sorted(lbl),True)
    assert not lock[rows].any() and np.allclose(scores[lock],2.2*lp[lock])
    toy=np.full_like(lp,-12.);cols=[i for i,v in enumerate(sorted(lbl)) if not v.startswith(('glm-','gpt-','kimi-'))]
    toy[:,cols[:2]]=[2.,1.9];toy[0,cols[0]]=12
    np.savez(cache,ids=q28.id.to_numpy(dtype=str),groups=np.maximum(np.arange(len(lp))-1,0))
    _,p33=correct33(q28,sorted(lbl),toy,toy.argmax(1),lock,cache,lambda *_:True)
    assert p33[1]==cols[1] and p33[0]==cols[0] and (p33[2:]==cols[0]).all()
    print("JOINT33_PREVIEW_OK",len(rows),len(set(g)),flush=True)
    assert hashlib.sha256''')
for i in [19,48,54]:
 s=''.join(nb['cells'][i]['source'])
 compile(s.split('\n',1)[1] if i!=54 else s,str(i),'exec')
(T/'LP22Joint.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
