import time,json,hashlib,os,sys
from pathlib import Path
import numpy as np,pandas as pd


def read_pairs(base,bundle,cfg,seq,classes,deadline):
    import torch
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    from safetensors.torch import load_file
    tok=Tokenizer.from_file(str(base/'tokenizer.json'))
    model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,trust_remote_code=False,dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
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
    ans=[]; start_gpu=time.time(); width=classes.shape[1]
    with torch.inference_mode():
        for start in range(0,len(seq),1):
            if time.time()>deadline:break
            batch=seq[start:start+1]
            ids=[x.ids[:383]+[eos] for x in tok.encode_batch(batch,add_special_tokens=False)]
            route=torch.tensor(classes[start:start+1].reshape(-1),device='cuda')
            tokens=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,device='cuda') for x in ids],batch_first=True,padding_value=eos).repeat_interleave(width,0)
            mask=torch.arange(tokens.size(1),device='cuda')[None,:]<torch.tensor(list(map(len,ids)),device='cuda').repeat_interleave(width)[:,None]
            inp=torch.cat([prefix[route],model.get_input_embeddings()(tokens[:,:-1])],1)
            h=model.model(inputs_embeds=inp,use_cache=False).last_hidden_state[:,7:][mask]
            losses=[torch.nn.functional.cross_entropy(model.lm_head(t).float(),v,reduction='none') for t,v in zip(h.split(96),tokens[mask].split(96))]
            values=torch.zeros_like(tokens,dtype=torch.float32)
            values[mask]=-torch.cat(losses)
            ans.append((values.sum(1)/mask.sum(1)).reshape(-1,width).cpu().numpy())
    print('Measured GPU seconds',time.time()-start_gpu,'texts',len(ans),'width',width,flush=True)
    return np.vstack(ans) if ans else np.empty((0,width))

def assets():
    b=next(x for x in (Path('/kaggle/input/datasets/harshitakumari256/ntl-atlas-bundle'),Path('/kaggle/input/ntl-atlas-bundle')) if x.is_dir())
    for f,d in [('atlas_config.json','7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc'),('atlas_trainable.safetensors','a5af76fc6bc5f465dac26f44dfb8e1122b149312e61ec8712e425db11e03e48c'),('oof_all.parquet','59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798')]:
        with (b/f).open('rb') as stream:
            h=hashlib.sha256()
            for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
            assert h.hexdigest()==d
    return b,json.loads((b/'atlas_config.json').read_text())

if __name__=='__main__':
    base,src,dest,limit=sys.argv[1:]
    bundle,cfg=assets()
    with np.load(src,allow_pickle=False) as d:
        classes=np.array([cfg['labels'].index(n) for n in d['names']])[d['top']]
        values=read_pairs(Path(base),bundle,cfg,d['texts'].tolist(),classes,float(limit))
        assert np.isfinite(values).all() and (values<=0).all()
        np.savez(dest,ll=values,idx=d['idx'][:len(values)])
