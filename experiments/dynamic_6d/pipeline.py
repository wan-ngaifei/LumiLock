
from pathlib import Path
import os,time,json,subprocess,sys
O=Path(__file__).resolve().parents[1];R=Path(os.environ["LUMILOCK_PROJECT_ROOT"]);py=sys.executable;env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(O/'code/.cache/matplotlib'))
def status(stage,**kw):(O/'pipeline_status.json').write_text(json.dumps(dict(stage=stage,time=time.time(),**kw),indent=2))
def run(name):
 with (O/(name+'.log')).open('x') as f:
  p=subprocess.Popen([py,'-u',str(O/'code'/(name+'.py'))],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);status(name,pid=p.pid);rc=p.wait()
 if rc:raise RuntimeError(f'{name} failed: {rc}')
try:
 run('clean_gate')
 if not json.loads((O/'clean_gate_summary.json').read_text())['passed']:status('CLEAN_GUARD_FAILED',reason='Ten extra ascending candidates exhausted; no attacks executed');sys.exit(0)
 run('run_suite');run('report_suite');status('complete')
except Exception as e:status('FAILED',error=str(e));raise
