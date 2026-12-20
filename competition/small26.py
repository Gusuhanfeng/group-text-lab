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

r=pd.read_csv('fusion/local25/retained.csv')
e['sha']=e.text.map(lambda x:hashlib.sha256(re.sub(r'\W','',x.casefold()).encode()).hexdigest())
e=e.drop_duplicates('sha').set_index('sha').loc[r.sha].reset_index()
assert (e.model==r.model).all()
e.to_parquet('fusion/local26/small.parquet')
