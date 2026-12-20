from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score, recall_score

roots=[Path('/kaggle/input/competitions/name-that-llm'), Path('/kaggle/input/name-that-llm'), Path('data'), Path('.')]
root=next((d for d in roots if all((d/f).is_file() for f in ('train.csv','test.csv'))),None)
if root is None: raise FileNotFoundError('Attach Name That LLM competition data')
train=pd.read_csv(root/'train.csv')
test=pd.read_csv(root/'test.csv')
enc=LabelEncoder()
y=enc.fit_transform(train.model)
groups=train.prompt_id.to_numpy()
x=train.text.fillna('').to_numpy()
xt=test.text.fillna('').to_numpy()
assert len(enc.classes_)==18 and test.id.is_unique and train.prompt_id.notna().all()
print('Rows, prompts, classes:',len(x),train.prompt_id.nunique(),len(enc.classes_))
# %%
def style(texts):
    rows=[]
    for t in texts:
        words=re.findall(r"\b\w+\b",t.lower())
        lens=np.array([len(w) for w in words] or [0])
        n=max(len(t),1)
        parts=[len(s.split()) for s in re.split(r'[.!?]+',t) if s.strip()] or [0]
        rows.append([n,len(words),len(set(words))/max(len(words),1),lens.mean(),lens.std(),
                     len(parts),np.mean(parts),np.std(parts),sum(c.isupper() for c in t)/n,
                     sum(c.isdigit() for c in t)/n]+[t.count(c)/n for c in ',.:;!?…—–-()[]“”’"/\n']+
                    [float((lens==i).mean()) for i in range(1,13)])
    return np.asarray(rows)

def scores(a,b,labels):
    outputs=[]
    for kind in ['word','char','style']:
        if kind=='style':
            scaler=StandardScaler()
            u=scaler.fit_transform(style(a))
            v=scaler.transform(style(b))
        else:
            vec=TfidfVectorizer(analyzer=kind,ngram_range=(1,2) if kind=='word' else (3,5),
                                lowercase=kind=='word',min_df=2,sublinear_tf=True,
                                max_features=150000 if kind=='word' else 250000,dtype=np.float32)
            u=vec.fit_transform(a)
            v=vec.transform(b)
        clf=LinearSVC(C=.05 if kind=='style' else 3.,class_weight='balanced',dual=True,
                      max_iter=5000,random_state=42).fit(u,labels)
        assert np.array_equal(clf.classes_,np.arange(len(enc.classes_)))
        logits=clf.decision_function(v)
        outputs.append((logits-logits.mean(axis=1,keepdims=True))/np.maximum(logits.std(axis=1,keepdims=True),1e-6))
    return np.stack(outputs,axis=1)
# %%
folds=list(GroupKFold(n_splits=5).split(x,y,groups))
oof=np.full((len(x),3,len(enc.classes_)),np.nan)
for k,(a,b) in enumerate(folds):
    assert not set(groups[a]).intersection(groups[b])
    oof[b]=scores(x[a],x[b],y[a])
    print('Completed fold',k+1,flush=True)
assert np.isfinite(oof).all()
def classify(s,w):
    return np.einsum('ijk,j->ik',s,w).argmax(1)
weights=[[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[.35,.55,.1],[.25,.55,.2],[.2,.7,.1],[.5,.35,.15]]
results=[]
for w in weights:
    pred=classify(oof,w)
    results.append([balanced_accuracy_score(y,pred),w])
print(pd.DataFrame(results,columns=['Grouped OOF balanced accuracy','Word / char / style']).to_string(index=False))
score,best=max(results,key=lambda z:z[0])
print('Selected weights',best)
pred=classify(oof,best)
print(pd.Series(recall_score(y,pred,average=None,zero_division=0),index=enc.classes_).sort_values())
pd.DataFrame({'id':train.id,'prompt_id':groups,'true':train.model,'prediction':enc.inverse_transform(pred)}).to_csv('validation.csv',index=False)
# %%
final=scores(x,xt,y)
assert np.isfinite(final).all()
submission=test[['id']].copy()
submission['model']=enc.inverse_transform(classify(final,best))
assert submission.id.equals(test.id) and submission.model.isin(enc.classes_).all()
submission.to_parquet('submission.parquet',index=False)
assert pd.read_parquet('submission.parquet').equals(submission)
print('Submission rows:',len(submission))
