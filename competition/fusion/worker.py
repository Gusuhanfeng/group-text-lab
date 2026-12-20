import time,json,hashlib,os,sys
from pathlib import Path
import numpy as np,pandas as pd
from rules_fusion import review,pairs,choose,calibrate

def read_pairs(base,bundle,cfg,seq,classes,deadline):
    import torch
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    from safetensors.torch import load_file
    tok=Tokenizer.from_file(str(base/'tokenizer.json'))
    model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
    eos=tok.token_to_id('<|endoftext|>')
    assert eos==model.config.eos_token_id==151643
    sd=load_file(str(bundle/'atlas_trainable.safetensors'),device='cuda:0')
    prefix=sd['prefix'].half()
    count=0
    def patch(a,b):
        def hook(module,inputs,out):
            x=torch.nn.functional.linear(inputs[0],a)
            return out+torch.bmm(x,b[route].transpose(1,2))*(cfg['alpha']/cfg['r'])
        return hook
    for name,layer in model.named_modules():
        if name.split('.')[-1] in cfg['targets'] and isinstance(layer,torch.nn.Linear):
            key='lm.'+name+'.lora_'
            layer.register_forward_hook(patch(sd[key+'A'].half(),sd[key+'B'].half()))
            count+=1
    assert count==180 and prefix.shape==(18,8,2560)
    ans=[]
    with torch.inference_mode():
        for start in range(0,len(seq),3):
            if time.time()>deadline:break
            batch=seq[start:start+3]
            ids=[x.ids[:383]+[eos] for x in tok.encode_batch(batch,add_special_tokens=False)]
            route=torch.tensor(classes[start:start+3].reshape(-1),device='cuda')
            tokens=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,device='cuda') for x in ids],batch_first=True,padding_value=eos).repeat_interleave(2,0)
            mask=torch.arange(tokens.size(1),device='cuda')[None,:]<torch.tensor(list(map(len,ids)),device='cuda').repeat_interleave(2)[:,None]
            inp=torch.cat([prefix[route],model.get_input_embeddings()(tokens[:,:-1])],1)
            h=model.model(inputs_embeds=inp,use_cache=False).last_hidden_state[:,7:][mask]
            losses=[torch.nn.functional.cross_entropy(model.lm_head(t).float(),v,reduction='none') for t,v in zip(h.split(96),tokens[mask].split(96))]
            values=torch.zeros_like(tokens,dtype=torch.float32)
            values[mask]=-torch.cat(losses)
            ans.append((values.sum(1)/mask.sum(1)).reshape(-1,2).cpu().numpy())
    return np.vstack(ans) if ans else np.empty((0,2))

def assets():
    b=next(x for x in (Path('/kaggle/input/datasets/harshitakumari256/ntl-atlas-bundle'),Path('/kaggle/input/ntl-atlas-bundle')) if x.is_dir())
    for f,d in [('atlas_config.json','7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc'),('atlas_trainable.safetensors','a5af76fc6bc5f465dac26f44dfb8e1122b149312e61ec8712e425db11e03e48c'),('oof_all.parquet','59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798')]:
        with (b/f).open('rb') as stream:
            h=hashlib.sha256()
            for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
            assert h.hexdigest()==d
    return b,json.loads((b/'atlas_config.json').read_text())

def main():
    from dp_fusion import post
    data,out,src,base,stop=sys.argv[1:]
    b,cfg=assets()
    names=cfg['labels']
    tr=pd.read_csv(Path(data)/'train.csv',dtype={'id':str})
    te=pd.read_csv(Path(data)/'test.csv',dtype={'id':str})
    sub=pd.read_parquet(out)
    assert sub.id.tolist()==te.id.tolist() and sub.id.is_unique
    with np.load(src,allow_pickle=False) as f,np.load('/kaggle/temp/groups_fusion.npz',allow_pickle=False) as g:
        assert f['ids'].tolist()==te.id.tolist()==g['ids'].tolist()
        z=f['logits'][:,[f['labels'].tolist().index(s) for s in names]]
        groups=g['groups']
    old=np.array([names.index(s) for s in sub.model])
    adj,fixed=review(z,groups,names,old,post)
    r,t=pairs(adj,fixed,names,groups)
    frame=pd.read_parquet(b/'oof_all.parquet').set_index('id',verify_integrity=True)
    assert set(tr.id)==set(frame.index)
    params=calibrate(frame.loc[tr.id,['LL_'+s for s in names]].values.astype(float),np.array([names.index(s) for s in tr.model]))
    ll=read_pairs(Path(base),b,cfg,te.text.fillna('').values[r].tolist(),t[r],float(stop)) if len(r) else np.empty((0,2))
    new=choose(adj,old,fixed,r[:len(ll)],t,ll,params)
    assert np.array_equal(old[fixed],new[fixed]) and len(new)==len(te)
    sub['model']=np.array(names)[new]
    print('Exact changes',int(((adj.argmax(1)!=old)&~fixed).sum()),'ATLAS',len(ll),'of',len(r),'net changes',int((old!=new).sum()),flush=True)
    tmp=out+'.fusion.tmp'
    sub.to_parquet(tmp,index=False)
    assert pd.read_parquet(tmp).equals(sub)
    os.replace(tmp,out)
if __name__=='__main__':main()
