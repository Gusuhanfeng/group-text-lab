from pathlib import Path
import ast,json,nbformat
nb=nbformat.read('fusion/top8_benchmark.ipynb',4)
for c in nb.cells:
 if c.source.startswith('%%writefile run8.py'):
  assert 'if not len(idx):return current' in c.source
  c.source=c.source.replace('if not len(idx):return current',"""if len(idx)!=len(frame):
            print('Incomplete ATLAS coverage, retaining original predictions',len(idx),len(frame))
            return current""")
  ast.parse(c.source.partition('\n')[2])
 if 'def evaluate8():' in c.source:
  c.source=c.source.replace("if deadline-time.time()<240:", "if deadline-time.time()<max(240,TOP8_RESERVE):")
  c.source='TOP8_RESERVE = 240\n'+c.source
  ast.parse(c.source)
nbformat.validate(nb)
nbformat.write(nb,'fusion/top8_full_only.ipynb')
