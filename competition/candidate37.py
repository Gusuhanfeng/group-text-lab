from pathlib import Path
import json
T=Path('fusion/local37')
n=json.loads((T/'Budget37.ipynb').read_text('utf8'))
def patch(i,x,y):
 c=n['cells'][i];s=''.join(c['source']);assert s.count(x)==1
 s=s.replace(x,y);compile(s.split('\n',1)[1],str(i),'exec');c['source']=s.splitlines(True)
patch(19,'        del E_q','        np.save("/kaggle/temp/eq37.npy",E_q)\n        del E_q')
patch(48,'def correct33(',Path('weighted37.py').read_text()+'\ndef correct33(')
patch(48,'    h=adjust(z,g)','''    h=adjust(z,g)
    from pathlib import Path
    if Path("/kaggle/temp/eq37.npy").exists():
        from sklearn.feature_extraction.text import TfidfVectorizer
        tf=TfidfVectorizer(stop_words="english",sublinear_tf=True).fit_transform(frame.text)
        h=weighted37(z,g,np.load("/kaggle/temp/eq37.npy",mmap_mode="r"),tf,h)''')
(T/'Candidate37.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
