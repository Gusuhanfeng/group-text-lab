from pathlib import Path
import json,ast,hashlib
d=Path('fusion/local28')
n=json.loads((d/'paysis_v1.ipynb').read_text('utf8'))
s=(d/'v1.txt').read_text('utf8')
code="""if FAST_COMMIT:
    import sys,subprocess,numpy as np
    import torch
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print('PREVIEW_GPU',devices,flush=True)
    assert len(devices)==2 and all('T4' in dev for dev in devices)
    GSQ_ASSETS=str(MOUNTS['ntl-olmo2-native24-final-inference-assets'])
"""+s[s.index('    def _find_ds('):s.index('    PREFIT = "/kaggle/temp/ntl666-prefit"')]+"""
    work=Path('/kaggle/temp/check28')
    work.mkdir(parents=True,exist_ok=True)
    tr28=pd.read_csv(Path(DATA)/'train.csv',dtype={'id':str})
    demo=pd.read_csv(TEST_CSV,dtype={'id':str})
    q28=pd.concat([demo,tr28.groupby('model',group_keys=False).sample(n=5,random_state=28)])[['id','text']].reset_index(drop=True)
    assert q28.id.is_unique and len(q28)==93
    q28.to_csv(work/'query.csv',index=False)
    cmd=[sys.executable,'-u','r27_stage.py','--query',str(work/'query.csv'),'--out',str(work/'probe.npz'),'--adapter-dir',R27_ADAPTER,'--reference',R27_REFERENCE,'--work',str(work/'base'),'--max-len','512','--batch-size','4','--time-limit-h','0.45','--wheels-assets',R27_WHEEL_ASSETS,'--label','r27']
    for shard in R27_SHARDS:
        assert Path(shard).is_file()
        cmd+=['--shard',shard]
    subprocess.run(cmd,check=True,env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false'),timeout=2100)
    with np.load(work/'probe.npz',allow_pickle=False) as probe:
        assert probe['ids'].tolist()==q28.id.tolist()
        lbl=probe['labels'].tolist()
        assert sorted(lbl)==sorted(tr28.model.unique())
        z=probe['logits'][:,[lbl.index(c) for c in sorted(lbl)]].astype(float)
        assert z.shape==(93,18) and probe['scored'].all() and np.isfinite(z).all() and (z.std(1)>1e-8).all()
        lp=z-np.logaddexp.reduce(z,axis=1,keepdims=True)
        assert np.allclose(np.exp(lp).sum(1),1)
        report=dict(rows=len(z),classes=len(lbl),seconds=float(probe['seconds']),devices=devices,lp_weight=2.0)
        print('R27_PREVIEW_OK',report,flush=True)
        Path('check28.json').write_text(json.dumps(report))
    assert hashlib.sha256(Path(OUT).read_bytes()).hexdigest()==fingerprint
"""
ast.parse(code)
(d/'preview.py').write_text(code,encoding='utf8')
for c in n['cells']:
 if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
n['cells'].append(dict(cell_type='code',id='preview28',source=code.splitlines(True),metadata={},outputs=[],execution_count=None))
(d/'NTL_Paysis_28.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
print(len(n['cells']),len(code))
