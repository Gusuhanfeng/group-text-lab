from overnight40 import *
from calibrated40 import calibrated40
s,k=18031,0
model=calibrate(s,k)[0]
with open('fusion/local38/b0/18031_0_0.pkl','rb') as f:rows=pickle.load(f)
for d in rows:
 ix,w,g,B,z,delta,agree,cos,sim,allowed,votes=d.values()
 tf=TfidfVectorizer(stop_words='english',sublinear_tf=True).fit_transform(X[ix])
 same=g[:,None]==g
 mask=(same & ~np.eye(len(ix),dtype=bool))*(same.sum(1)<=18)[:,None]
 basic=np.maximum(-4.,mask@np.log1p(-softmax(B,1).clip(0,.9999)))
 u,v=np.where((cos>.45)&~np.eye(len(ix),dtype=bool))
 trust=expit(model.decision_function(features(cos[u,v],sim[u,v],mc[ix[u],ix[v]])[:,:5]))
 total=np.zeros_like(B)
 np.add.at(total,u,np.log1p(-(trust[:,None]*softmax(B/.9,1)[v]).clip(0,.9999)))
 expected=B+.65*np.maximum(total*1.7,-6)+.35*basic
 for bs in (17,128,512):
  actual=calibrated40(B,qe[ix],tf,B+basic,model.coef_[0],model.intercept_[0],block=bs)
  assert np.allclose(actual,expected,atol=1e-4) and np.array_equal(actual.argmax(1),expected.argmax(1))
print('PASS',len(rows),'batches x 3')
