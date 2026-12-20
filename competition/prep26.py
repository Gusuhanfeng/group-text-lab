from pathlib import Path
s=Path('ext25.py').read_text()
s=s[:s.index("e=e[e.model")]+"""
r=pd.read_csv('fusion/local25/retained.csv')
e['sha']=e.text.map(lambda x:hashlib.sha256(re.sub(r'\W','',x.casefold()).encode()).hexdigest())
e=e.drop_duplicates('sha').set_index('sha').loc[r.sha].reset_index()
assert (e.model==r.model).all()
e.to_parquet('fusion/local26/small.parquet')
"""
Path('small26.py').write_text(s)
