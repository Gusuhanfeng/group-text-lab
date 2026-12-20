import subprocess,sys
from datetime import datetime
for task in ['build43.py','overnight43.py']:
 if datetime.now()<datetime(2026,12,20,7,40):
  subprocess.run([sys.executable,'-u',task],check=True)
