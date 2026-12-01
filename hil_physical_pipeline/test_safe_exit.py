"""Exercise q/interrupt cleanup using a mock rig and an existing calibration."""
import sys,json
from pathlib import Path
import run_physical_attack as app
from projector import QuitRequested
observed=[];original=app.MockRig
class TrackedRig(original):
 def __init__(self,*a,**k):super().__init__(*a,**k);observed.append(self)
counter=[0]
def quit_on_inner_step(self):
 counter[0]+=1
 if counter[0]==3:raise QuitRequested()
app.MockRig=TrackedRig;app.Projector.poll=quit_on_inner_step
root=Path(__file__).resolve().parent;source=Path(json.loads((root/'runs/latest_calibration_mock.json').read_text())['path']);profile=json.loads((source/'hardware_profile.json').read_text())
sys.argv=['run_physical_attack.py','--mock','--skip_calib',str(source),'--rounds','3','--inner_steps','2','--device','cpu']
for key,value in profile.items():
 if key=='mock' or value is None:continue
 sys.argv+=['--'+key]+([str(x) for x in value] if isinstance(value,list) else [str(value)])
run=app.main();assert observed and observed[0].frame.max()==0;status=json.loads((run/'status.json').read_text());assert status['status']=='interrupted';print('SAFE_EXIT_BLACK_FRAME_PASSED',run)
