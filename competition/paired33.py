from pathlib import Path
import subprocess,sys
for mode in ['qwen','weak','late']:
 d='fusion/local33/'+mode+'matched'
 Path(d).mkdir(exist_ok=True)
 for prefix in ['','check']:
  file=Path(prefix+mode+'matched33.py')
  file.write_text(Path(prefix+mode+'33.py').read_text(encoding='utf8').replace('seed*5531','seed*6503').replace('fusion/local33/'+mode,d),encoding='utf8')
  subprocess.run([sys.executable,str(file)],check=True)
