from kernels import *
import zipfile,hashlib
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier
d=Path('fusion/local25')
ext=[]
for f,k in [('prvsiyan','passages.csv'),('alisheryusufov','train.csv'),('willrice','passages.csv'),('seyitkaangunes','ntl_extra_passages_claude.csv')]:
 z=zipfile.ZipFile(d/(f+'.zip'));a=pd.read_csv(z.open(k)).rename(columns={'label':'model'})
 print(f,len(a),a.model.isin(enc.classes_).sum())
 ext.append(a[['text','model']].assign(src=f))
e=pd.concat(ext,ignore_index=True).dropna()
e=e[e.model.isin(enc.classes_)&e.text.str.split().str.len().between(40,250)].copy()
def key(x):return re.sub(r'\W','',x.casefold())
e['key']=e.text.map(key)
e=e[~e.key.isin(set(map(key,tr.text)))].drop_duplicates('key')
seen=set()
def overlap(s):
 words=re.findall(r'\w+',s.lower())
 grams={hash(tuple(words[j:j+8])) for j in range(len(words)-7)}
 if len(grams&seen)>=max(3,.15*len(grams)):return True
 seen.update(grams);return False
for s in tr.text:overlap(s)
e=e[~e.text.map(overlap)].reset_index(drop=True)
print('retained',len(e))
pd.crosstab(e.model,e.src).to_csv(d/'export_corpus.csv')
e[['model','src']].assign(sha=e.key.map(lambda x:hashlib.sha256(x.encode()).hexdigest())).to_csv(d/'export_retained.csv',index=False)
T=pd.concat([tr.text,e.text],ignore_index=True);yt=enc.transform(e.model)
out={}
for kind,rg in [('word',(1,2)),('char',(2,4)),('shape',(2,4))]:
 text=T if kind!='shape' else T.map(lambda x:re.sub('[a-zA-Z]+',lambda m:m[0].lower() if m[0].lower() in ENGLISH_STOP_WORDS else ('U' if m[0][0].isupper() else 'x')+str(min(len(m[0]),9)),x))
 M=HashingVectorizer(analyzer='word' if kind!='char' else 'char',ngram_range=rg,lowercase=False,n_features=2**17,alternate_sign=False,token_pattern=r'\w+|[^\w\s]',dtype=np.float32).transform(text)
 M.data=np.log1p(M.data);M=normalize(M)

 clf=SGDClassifier(loss='modified_huber',alpha=.0001,max_iter=14,tol=None,class_weight='balanced',random_state=25,n_jobs=4)
 clf.fit(M[N:],yt)
 scores=clf.decision_function(M[:N])
 old=np.load(d/'ext.npz')[kind+'all']
 print(kind,np.max(abs(scores-old)))
 assert np.allclose(scores,old,atol=1e-5)
 out[kind+'W']=clf.coef_;out[kind+'b']=clf.intercept_
np.savez_compressed(d/'weights25.npz',**out,labels=enc.classes_.astype('U'))
