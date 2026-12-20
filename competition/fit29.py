from fit28 import *
import lightgbm as lgb
O=Path('fusion/local29')
spec=json.loads((O/'spec.json').read_text())
f=pd.concat([pd.read_csv(O/(k+'_features.csv'),dtype={'id':str}).set_index('id').add_prefix(k+':') for k in ['flash','glm53']],axis=1)
for k in spec['diff_features']:f['d:'+k]=f['flash:'+k]-f['glm53:'+k]
pair=pd.read_parquet(O/'paired_token_features.parquet')
assert f.index.is_unique and pair.index.is_unique
Z=np.c_[f.loc[tr.id,spec['features_54']],pair.loc[tr.id,spec['features_61']]]
assert Z.shape==(2699,115) and np.isfinite(Z).all()
def train29(x):
 seed,k=x
 with load(f'fusion/nested18/{seed}/{k}.npz') as z:a,b=z['train'],z['ix']
 assert not set(G[a])&set(G[b])
 sc=StandardScaler().fit(Z[a]);h=sc.transform(Z)
 prob=LogisticRegression(C=.025,max_iter=1000).fit(h[a],y[a]).predict_proba(h[b])
 trees=[]
 for r in [42,1042,2042]:
  mdl=lgb.LGBMClassifier(objective='multiclass',num_class=18,n_estimators=220,learning_rate=.03,num_leaves=15,min_child_samples=25,subsample=.8,colsample_bytree=.7,reg_alpha=1.,reg_lambda=5.,random_state=r,verbosity=-1,n_jobs=2).fit(h[a],y[a])
  trees.append(mdl.booster_.predict(h[b],num_threads=2))
 auxpair={}
 for kind,z in [('prefix',Z),('joint',np.c_[Z,L,S,q,native]),('compact',np.c_[Z[:,48:54],q[:,9]-q[:,10],native[:,9]-native[:,10],L[:,9]-L[:,10]])]:
  take=a[np.isin(y[a],[9,10])];u=StandardScaler().fit(z[take]).transform(z).clip(-6,6)
  for C in [.001,.01,.1,1.]:
   auxpair[kind+str(C)]=LogisticRegression(C=C,max_iter=1000).fit(u[take],y[take]).decision_function(u[b])
 np.savez(O/f'pb{seed}_{k}',ix=b,lp=np.log((.55*prob+.45*np.mean(trees,0)).clip(1e-8)),**auxpair)
 log(x)
with ThreadPoolExecutor(3) as pool:list(pool.map(train29,jobs))
