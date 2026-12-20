import os,signal,subprocess as sp,time,shutil
from pathlib import Path
class Expired(BaseException):pass
class Budget:
 def __init__(self,end):
  self.end=end
  self.children=[]
 def __getattr__(self,key):return getattr(sp,key)
 def remaining(self):
  left=self.end-time.monotonic()
  if left<=0:raise Expired()
  return left
 def Popen(self,*args,**kw):
  self.remaining()
  kw['start_new_session']=True
  child=sp.Popen(*args,**kw)
  self.children.append(child)
  wait=child.wait
  def bounded(timeout=None):
   if child.poll() is not None:return child.returncode
   try:return wait(timeout=min(self.remaining(),float('inf') if timeout is None else timeout))
   except sp.TimeoutExpired:
    self.stop()
    raise Expired()
  child.wait=bounded
  return child
 def run(self,*args,**kw):
  check=kw.pop('check',False)
  timeout=kw.pop('timeout',None)
  if kw.pop('capture_output',False):kw.update(stdout=sp.PIPE,stderr=sp.PIPE)
  child=self.Popen(*args,**kw)
  try:out,err=child.communicate(timeout=min(self.remaining(),float('inf') if timeout is None else timeout))
  except sp.TimeoutExpired:
   self.stop()
   raise Expired()
  result=sp.CompletedProcess(child.args,child.returncode,out,err)
  if check:result.check_returncode()
  return result
 def stop(self):
  for p in self.children:
   if p.poll() is None:
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    sp.Popen.wait(p,timeout=8)
def guarded36(code,ns,start,limit,field):
 out=Path(ns['OUT']);validate=ns['validate_submission']
 validate(out)
 backup=out.with_name('safe36.bak')
 shutil.copyfile(out,backup)
 validate(backup)
 budget=Budget(start+limit)
 ns['budget36']=budget
 try:
  budget.remaining()
  exec(code,ns)
  validate(out)
 except (Expired,Exception) as e:
  budget.stop()
  os.replace(backup,out)
  validate(out)
  ns[field]=dict(status='fallback_s10' if field=='report' else 'skipped',reason=repr(e))
  print(field,ns[field],flush=True)
 finally:
  budget.stop()
  backup.unlink(missing_ok=True)
  ns['subprocess']=sp
