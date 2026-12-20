from pathlib import Path
files = ["data/train.csv","data/test.csv","qa/distinct.dll","qa/qwen3token.json",
         "qa/oof__q38r4__oof.npz","qa/oof_all.parquet","qa/all-MiniLM-L6-v2.features.npy",
         "fusion/distil15.npz","fusion/local27/native.npz","fusion/nested18/semantic.npy",
         "fusion/test22/qwen.npz","fusion/local43/parameters.json"]
for s in (18031,18079):
    for k in range(5):
        files.extend([f"fusion/local29/pb{s}_{k}.npz", f"fusion/local27/fold{s}_{k}.npz",
                      f"fusion/local28/heads{s}_{k}.npz",f"fusion/nested18/{s}/{k}.npz"])
missing=[f for f in files if not Path(f).is_file()]
for f in missing:
    print("missing", f)
print(len(missing), "missing of", len(files))
if missing:
    raise SystemExit(1)
import grid73
print("Imports OK")
