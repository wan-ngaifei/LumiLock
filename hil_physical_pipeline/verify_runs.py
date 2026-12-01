"""Read-only verification of saved runs; emits one evidence summary JSON."""
import json,csv
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent;results=[]
for parent in [root/'runs',root/'evidence/server/runs']:
 for run in sorted(parent.glob('*')):
  if not run.is_dir() or not (run/'status.json').exists():continue
  status=json.loads((run/'status.json').read_text());audit=json.loads((run/'model_audit.json').read_text());rounds=list(csv.DictReader((run/'outer_rounds.csv').open())) if (run/'outer_rounds.csv').exists() else [];anchor=np.asarray(Image.open(run/'baseline/gray_pattern_40x40.png')).astype(int) if rounds else None
  for r in rounds:
   folder=run/f'round_{int(r["round"]):02d}';p=np.asarray(Image.open(folder/'pattern_40x40.png')).astype(int);assert np.array_equal(p.sum((0,1)),[204000]*3);assert abs(p-anchor).max()<=38;assert float(r['best_real_J'])<=float(r['anchor_before_J'])+1e-8
   if r['accepted']=='True':anchor=p
  if rounds:assert np.array_equal(anchor,np.asarray(Image.open(run/'best_pattern.png')))
  if not audit['analytic_mock_victim']:assert audit['sha256_before']==audit['sha256_after'] and audit['parameters_and_BN_unchanged'] and audit['all_parameters_frozen']
  assert len(rounds)==status['completed_rounds'];results.append({'run':str(run.relative_to(root)),'status':status['status'],'rounds':len(rounds),'analytic_mock':audit['analytic_mock_victim'],'constraint_and_anchor_audit':'passed','frozen_model_audit':'passed' if not audit['analytic_mock_victim'] else 'analytic fixture'})
print(json.dumps({'runs':results,'all_passed':True},indent=2))
