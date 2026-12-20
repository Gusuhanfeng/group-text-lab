from pathlib import Path
import subprocess,sys
for weight in [.25,.55]:
 folder=f'local31/native{int(weight*100)}'
 Path('fusion',folder).mkdir(exist_ok=True)
 s=Path('stress31.py').read_text().replace('local31/stress',folder).replace('z=.6*(p+.25*svc[m])+.4*native[ix]',f'z={1-weight}*(p+.25*svc[m])+{weight}*native[ix]')
 assert s.count(f'{weight}*native[ix]')==1
 for i,src in enumerate([s,Path('hold31.py').read_text().replace('local31/stress',folder)]):
  f=Path(f'native31_{int(weight*100)}_{i}.py')
  f.write_text(src)
  subprocess.run([sys.executable,str(f)],check=True)
