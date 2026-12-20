import pandas as pd
a=pd.read_csv('fusion/aligned.csv')
b=pd.read_csv('fusion/control8.csv')
assert len(a)==450 and len(b)==180
idx=['proxy','rate','seed','fold']
x=pd.concat([a,b[b.method!='base']]).pivot(index=idx,columns='method',values='BA')
assert not x.isnull().any().any()
assert (x.base==b[b.method=='base'].set_index(idx).BA.reindex(x.index)).all()
x['fixed_delta']=x.fixed-x.match_only
x['win']=x.fixed>x.match_only
x.groupby(level=[0,1]).mean().to_csv('fusion/summary8.csv')
print(x.groupby(level=0).mean().round(6).to_string())
print(x.groupby(level=[0,1]).mean()[['fixed_delta','win']])
