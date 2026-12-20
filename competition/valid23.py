if FAST_COMMIT:
    import os, sys, numpy as np, torch
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    from transformers import AutoModel,AutoTokenizer
    from concurrent.futures import ThreadPoolExecutor
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.preprocessing import normalize,StandardScaler
    from sklearn.metrics import balanced_accuracy_score
    from scipy.special import log_softmax
    from scipy.cluster.hierarchy import linkage,fcluster
    from scipy.spatial.distance import squareform
    from tokenizers import Tokenizer
    import duel_apply as duel, atlas_rules as rules, fusion23 as fusion
    from prompt_dp import distinct_marginals
    from sibling_variant import choose
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    labels=VALID_LABELS
    backbone,adapter=duel.folders(Path('/kaggle/input'))
    tr,ll,y=rules.read_train(Path(DATA)/'train.csv',adapter/'oof_all.parquet',labels,json.loads((adapter/'atlas_config.json').read_text())['labels'])
    lengths=duel.sizes(Tokenizer.from_file(str(backbone/'tokenizer.json')),tr)
    ck=MOUNTS['ntl-handwriting-blend']/'deberta_v3_large'
    tok=AutoTokenizer.from_pretrained(str(ck/'encoder'),local_files_only=True)
    def encode(k):
        device='cuda:'+str(k)
        model=AutoModel.from_pretrained(str(ck/'encoder'),local_files_only=True).to(device).eval()
        indices=np.argsort(tr.text.str.len().values)[k::2]
        chunks=[]
        with torch.no_grad():
            for part in np.array_split(indices,int(np.ceil(len(indices)/16))):
                bt=tok(tr.text.iloc[part].tolist(),truncation=True,max_length=192,padding=True,return_tensors='pt').to(device)
                mask=bt.attention_mask.unsqueeze(-1).float()
                h=model(**bt).last_hidden_state
                chunks.append(((h*mask).sum(1)/mask.sum(1)).cpu().numpy())
        print('GPU rows',k,len(indices),flush=True)
        return indices,np.vstack(chunks)
    with ThreadPoolExecutor(2) as pool: enc=list(pool.map(encode,[0,1]))
    order=np.concatenate([x[0] for x in enc])
    assert np.array_equal(np.sort(order),np.arange(len(tr)))
    emb=np.vstack([x[1] for x in enc])[np.argsort(order)]
    assert np.isfinite(emb).all()
    # Public training archive replay, no hidden labels or training-set predictions from the packaged head.
    metrics=[]
    def standard(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-8)
    for fold,(a,b) in enumerate(GroupKFold(5).split(tr,y,tr.prompt_id)):
        assert not set(tr.prompt_id.iloc[a])&set(tr.prompt_id.iloc[b])
        h=normalize(StandardScaler().fit(emb[a]).transform(emb))
        deb=standard(Ridge(alpha=.5).fit(h[a],np.eye(18)[y[a]]).predict(h[b]))
        z=ll-ll.mean(1,keepdims=True)
        z=StandardScaler().fit(z[a]).transform(z)
        lp=LogisticRegression(C=.1,max_iter=500).fit(z[a],y[a]).predict_log_proba(z[b])
        moments=rules.fit_pairs(ll[a],y[a],lengths[a])
        rng=np.random.default_rng(2300+fold)
        for scenario in ('full','sparse','skew'):
            rates={'full':np.ones(18),'sparse':np.full(18,.45),'skew':rng.permutation(np.linspace(.2,1,18))}[scenario]
            keep=rng.random(len(b))<rates[y[b]]
            for j in range(18):keep[np.flatnonzero(y[b]==j)[0]]=True
            ix=b[keep];frame=tr.iloc[ix][['id','text']].reset_index(drop=True)
            mat=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(frame.text)
            sim=.55*(mat@mat.T).toarray()+.45*(h[ix]@h[ix].T)
            g=fcluster(linkage(squareform(np.clip(1-sim,0,2),checks=False),method='average'),.72,criterion='distance')
            logits=log_softmax(.65*(lp[keep]+.5*deb[keep]),axis=1)
            current=logits.argmax(1);locked=np.zeros(len(ix),bool)
            rows,pairs,gaps=rules.request(frame,logits,current,locked,labels,True)
            vals=ll[ix[rows,None],pairs]
            votes=rules.compare(moments,pairs,lengths[ix[rows]],vals)
            old=rules.WEIGHT*votes>gaps
            new=choose(tr.iloc[a].reset_index(drop=True),ll[a],y[a],lengths[a],labels,pairs,gaps,lengths[ix[rows]],vals,votes)
            if (new!=old).sum()<=len(ix)//100:old=new
            ref=current.copy();ref[rows]=pairs[np.arange(len(rows)),old.astype(int)]
            ans,stats=fusion.revise(logits,g,deb[keep],rows,pairs,gaps,votes,current,ref,locked,distinct_marginals)
            assert np.isin(ans,np.arange(18)).all()
            metrics.append([fold,scenario,len(ix),balanced_accuracy_score(y[ix],ref),balanced_accuracy_score(y[ix],ans),stats['changed'],stats['changed']<=len(ix)*.02])
        print('Training archive fold',fold,metrics[-3:],flush=True)
    check=pd.DataFrame(metrics,columns=['fold','scenario','n','reference','candidate','changes','within_cap'])
    check['gain']=check.candidate-check.reference
    check['guarded_gain']=check.gain.where(check.within_cap,0.)
    check.to_csv('validation23.csv',index=False)
    print('V23_GPU_REPLAY',check.groupby('scenario')[['gain','guarded_gain']].mean().to_dict(), 'passed_cap',int(check.within_cap.sum()),'total',len(check),flush=True)
