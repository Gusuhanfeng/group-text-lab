from pathlib import Path
s=Path('ext25.py').read_text()
s=s[:s.index(" for subset in")]+"""
 clf=SGDClassifier(loss='modified_huber',alpha=.0001,max_iter=14,tol=None,class_weight='balanced',random_state=25,n_jobs=4)
 clf.fit(M[N:],yt)
 scores=clf.decision_function(M[:N])
 old=np.load(d/'ext.npz')[kind+'all']
 print(kind,np.max(abs(scores-old)))
 assert np.allclose(scores,old,atol=1e-5)
 out[kind+'W']=clf.coef_;out[kind+'b']=clf.intercept_
np.savez_compressed(d/'weights25.npz',**out,labels=enc.classes_.astype('U'))
"""
Path('save25.py').write_text(s.replace("d/'corpus.csv'","d/'export_corpus.csv'").replace("d/'retained.csv'","d/'export_retained.csv'"))
