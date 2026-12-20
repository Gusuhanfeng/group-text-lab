import json,hashlib,ast,pathlib
D=pathlib.Path('fusion/local28')
nb=json.loads((D/'paysis_v1.ipynb').read_text('utf8'))
new=json.loads(json.loads(pathlib.Path('fusion/local27/pub.json').read_text('utf8'))['blob']['source'])
def code(n):return [''.join(c['source']).strip() for c in n['cells'] if c['cell_type']=='code']
print(len(code(nb)),len(code(new)),len(nb['metadata']['kaggle']['dataSources']))
for i,s in enumerate(code(nb)):
 print(i,len(s),s[:45].encode('ascii','replace').decode().replace('\n',' '),s in code(new))
 if s.startswith('%%writefile') and s.splitlines()[0].endswith('.py'):ast.parse(s.split('\n',1)[1])
(D/'v1.txt').write_text('\n'.join(code(nb)),encoding='utf8')
