import json,nbformat as nb
from pathlib import Path
source=json.load(open('upstream/two-stage-lora-part-two.ipynb',encoding='utf8'))
cells=[nb.v4.new_markdown_cell("""# Name That LLM | Prompt-grouped diagnostics and two-stage transfer
Adapted from [Nishant Dahal, Two-stage LoRA, part two](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two?scriptVersionId=361316791), [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Original adapter training, external pool and inference recipe by the upstream contributors. See credits below.

Changes: prompt-disjoint diagnostic on the competition training set, per-reader consistency checks, ML input validation, stable posterior normalization and Parquet round-trip checks. The diagnostic measures a **separate character classifier**, since the supplied LoRA and DeBERTa checkpoints used training labels. The diagnostic score is not a cross-validation estimate of the pretrained ensemble.""")]
diag="""from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
assert train.id.is_unique and test.id.is_unique and set(train.model)==set(LABELS)
assert torch.cuda.device_count() >= 2
def diagnostic():
    prediction=np.full(len(y),-1)
    for a,b in GroupKFold(n_splits=5).split(train,y,train.prompt_id):
        assert not set(train.prompt_id.iloc[a]) & set(train.prompt_id.iloc[b])
        tf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,lowercase=False,sublinear_tf=True,max_features=250000,dtype=np.float32)
        head=LinearSVC(C=3.,class_weight='balanced',dual=True,random_state=42,max_iter=5000)
        head.fit(tf.fit_transform(train.text.iloc[a]),y[a])
        prediction[b]=head.predict(tf.transform(train.text.iloc[b]))
    assert (prediction>=0).all()
    print('Training data only | character baseline | grouped balanced accuracy',balanced_accuracy_score(y,prediction))
diagnostic()"""
for i,c in enumerate(source['cells']):
 if c['cell_type']!='code':continue
 s=''.join(c['source']).replace('    LOGIT[rows] +=','    assert P.shape==LOGIT[rows].shape and np.isfinite(P).all() and np.allclose(P.sum(1),1,atol=1e-4)\n    LOGIT[rows] +=')
 s=s.replace('P = sinkhorn(P)','P = sinkhorn(np.maximum(P.astype(np.float64), 1e-30))\n    assert np.isfinite(P).all() and np.allclose(P.sum(1),1)')
 if i==12:s+="""
check=pd.read_parquet('submission.parquet')
assert check.columns.tolist()==['id','model'] and check.id.tolist()==test.id.astype(str).tolist()
assert check.model.isin(LABELS).all() and check.id.is_unique
print('Parquet check passed:',len(check))"""
 compile(s,'cell','exec')
 cells.append(nb.v4.new_code_cell(s))
 if i==1:cells.append(nb.v4.new_code_cell(diag))
credits=''.join(source['cells'][-1]['source'])
cells.append(nb.v4.new_markdown_cell('## Upstream notes by Nishant Dahal (original experiments and credits)\n\n'+credits))
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
nb.validate(book)
nb.write(book,'transfer.ipynb')
