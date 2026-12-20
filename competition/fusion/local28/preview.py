if FAST_COMMIT:
    import sys,subprocess,numpy as np
    import torch
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print('PREVIEW_GPU',devices,flush=True)
    assert len(devices)==2 and all('T4' in dev for dev in devices)
    GSQ_ASSETS=str(MOUNTS['ntl-olmo2-native24-final-inference-assets'])
    def _find_ds(owner, slug):
        for _p in (Path("/kaggle/input/datasets") / owner / slug, Path("/kaggle/input") / slug, Path("/kaggle/input") / owner / slug):
            if _p.is_dir():
                return _p
        _hits = [p for p in Path("/kaggle/input").rglob(slug) if p.is_dir()]
        assert _hits, f"dataset {owner}/{slug} not mounted"
        return _hits[0]
    R27_ADAPTER = str(_find_ds("nischaydnk", "e162_adapter"))
    R27_REFERENCE = str(_find_ds("takasuh168", "qwen38-27b-nf4-name-that-llm"))
    R27_SHARDS = [str(_find_ds("nischaydnk", f"ntl-27b-nf4-shard{i}") / f"model-{i:05d}-of-00004.safetensors") for i in range(1, 5)]
    R27_WHEEL_ASSETS = GSQ_ASSETS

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
