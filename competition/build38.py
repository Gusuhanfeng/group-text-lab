from pathlib import Path
import json
T=Path('fusion/local38');T.mkdir(exist_ok=True)
n=json.loads(Path('fusion/local37/Candidate37.ipynb').read_text('utf8'))
s="""
    from duel_apply import weighted37,adjust
    emb38=Path('/kaggle/temp/eq37.npy')
    subprocess.run([sys.executable,'-u','qwen_groups.py','--base',str(MOUNTS['qwen-3-embedding/8b']),'--assets',str(Path(GSQ_ASSETS)/'ntl-native-q8-multidepth-fivefold-0679'),'--query',str(work/'query.csv'),'--out',str(emb38),'--work',str(work/'q38')],check=True,timeout=1200)
    E38=np.load(emb38).astype('float32')
    assert len(E38)==93 and np.isfinite(E38).all()
    G38=capped_agglo(E38@E38.T,18,.70)
    np.savez(cache,ids=q28.id.to_numpy(dtype=str),groups=G38)
    for scale38 in [2.2,.12]:
        X38=scale38*lp
        A38=adjust(X38,G38)
        W38=weighted37(X38,G38,E38,tf,A38,17)
        assert np.allclose(W38,weighted37(X38,G38,E38,tf,A38,256),atol=1e-4)
        Z38,p38=correct33(q28,sorted(lbl),X38,X38.argmax(1),lock,cache,kimi_plan.can_write)
        assert np.isfinite(Z38).all() and np.array_equal(Z38[lock],X38[lock])
        print('ENHANCED38_CHECK',scale38,E38.shape,len(set(G38)),int((abs(W38-A38).max(1)>1e-5).sum()),flush=True)
    assert np.max(abs(W38-A38))>1e-5
    print('ENHANCED38_OK',flush=True)
"""
c=n['cells'][54];c['source']+=s.splitlines(True)
for c in n['cells']:
 if c['cell_type']=='code':
  s=''.join(c['source']);compile(s.split('\n',1)[1] if s.startswith('%%') else s,'check','exec')
(T/'Enhanced38.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
for i in range(2):
 (T/f'b{i}').mkdir(exist_ok=True)
 for kind in ['cache','joint']:
  s=Path(kind+'37_0.py').read_text(encoding='utf-8-sig').replace('local37','local38').replace('b0/',f'b{i}/').replace("'b0'",f"'b{i}'").replace('37817',str(38311+i*168))
  if kind=='joint':
   s=s.replace('    Z=np.stack(P);','''    ref=P[177]
    P=[B,P[1],ref]
    for threshold in [.68,.72,.76,.80]:
     for cut in [.04,.10,.16]:
      cross=(cos>threshold)&(sim>cut)&~same
      for power in [.5,1.,2.]:
       A=(mask*trust+cross*trust*lex*power)@np.log1p(-softmax(B/1.2,1).clip(0,.9999))
       for scale in [1.35,1.8,2.15]:
        P.append(B+scale*np.maximum(-4.,.65*A+.35*(mask@np.log1p(-softmax(B/1.2,1).clip(0,.9999)))))
    Z=np.stack(P);''').replace(" (R/'b"+str(i)+"/grid.json').write_text(json.dumps(grid))"," pass")
  Path(kind+f'38_{i}.py').write_text(s,encoding='utf8')
