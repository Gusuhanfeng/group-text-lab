import requests,concurrent.futures,re,json
r=requests.get('https://api.github.com/search/repositories',params={'q':'name-that-llm kaggle','sort':'updated','per_page':60},timeout=20).json()['items']
def read(i):
 try:
  n=i['full_name']
  s=requests.get(f"https://raw.githubusercontent.com/{n}/{i['default_branch']}/README.md",timeout=12)
  if s.ok:return [n,i['pushed_at'],re.findall(r'^.*(?:0\.7[45-9]\d|atlas|paired covariance).*$',s.content.decode('utf8','replace'),re.I|re.M)[:12]]
 except Exception:pass
with concurrent.futures.ThreadPoolExecutor(8) as ex:z=list(filter(bool,ex.map(read,r)))
json.dump(z,open('fusion/local30/github.json','w'))
print(len(r),len(z))
for n,d,ls in z:
 if ls:print(n,' '.join(ls)[:150])
