import json,ast
from pathlib import Path
r=Path('fusion/local60')
nb=json.loads((r/'Priority60.ipynb').read_text('utf8'))
def get(i):return ''.join(nb['cells'][i]['source'])
s=get(54).replace('index[:5]','index[:10]').replace('==93','==183').replace('(93,18)','(183,18)')
assert '93' not in s
s+="""
if FAST_COMMIT:
    import json, shutil, time, glob
    assert len(q28)==183 and len(q28)*.4>=50
    ns60=globals().copy()
    ns60.update(FAST_COMMIT=False,NB_T0=time.time()-(time.monotonic()-NOTEBOOK_STARTED),
                FINAL_LOGITS=str(work/'base60.npz'),base_class_order=np.array(sorted(lbl)),
                OUT='/kaggle/working/check60.parquet',EXPECTED_IDS=q28.id.tolist())
    exec('def validate_submission(path):'+""" +repr(get(2).split('def validate_submission(path):')[1].split('import os,signal')[0])+""",ns60)
    np.savez(ns60['FINAL_LOGITS'],ids=np.array(q28.id.tolist(),dtype=str),labels=np.array(sorted(lbl)),logits=2.2*lp)
    pd.DataFrame(dict(id=q28.id,model=np.array(sorted(lbl))[lp.argmax(1)])).to_parquet(ns60['OUT'],index=False)
    ns60['validate_submission'](ns60['OUT'])
    print('PRIORITY60_REAL_GLM_START',len(q28),flush=True)
"""
for i in (23,34,35):
 if i==35:s+="    ns60['V1_TEST_CSV']=str(work/'query.csv')\n    assert os.stat(ns60['V1_OUT']).st_dev==os.stat(ns60['OUT']).st_dev\n"
 s+='    exec('+repr(get(i))+',ns60)\n'
s+="""
    rep60=ns60['report']
    assert rep60['status']=='applied' and rep60['member_mode']=='int4_512_flash_iq3_pb115'
    assert all(rep60['times'][k]>0 for k in ['flash','int4','fit'])
    with np.load('/kaggle/temp/prefix-votes.npz',allow_pickle=False) as d60:
        assert 50<=d60['sel_mask'].sum()==rep60['n_blended']<=int(len(q28)*.40)
        assert d60['logits'].shape==(len(q28),18) and np.isfinite(d60['logits']).all()
        assert np.array_equal(d60['ids'],q28.id.to_numpy())
        assert np.array_equal(d60['labels'][d60['logits'].argmax(1)],ns60['validate_submission'](ns60['OUT']).model.to_numpy())
    assert hashlib.sha256(Path(OUT).read_bytes()).hexdigest()==fingerprint
    Path(ns60['OUT']).unlink()\n    print('PRIORITY60_REAL_GLM_OK',rep60['n_blended'],rep60['times'],rep60['changed'],flush=True)
"""
nb['cells'][54]['source']=s.splitlines(True)
compile(s,'preview','exec')
for i in [23,34,35]:compile(get(i),str(i),'exec')
assert all(get(i)==''.join(c['source']) for i,c in enumerate(json.loads((r/'Priority60.ipynb').read_text('utf8'))['cells']) if i!=54)
(r/'Priority60Preview.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
print('ok')
