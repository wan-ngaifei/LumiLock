from pathlib import Path
import json,os
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'.cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
def report(run,rows,final):
 run=Path(run)
 if rows:
  fig,ax=plt.subplots(figsize=(8,4))
  for key in ['proxy_before','proxy_after','real_J','best_real_J']:ax.plot([r['round'] for r in rows],[r[key] for r in rows],'-o',label=key)
  ax.set(xlabel='Outer round',ylabel='Target J');ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(run/'proxy_vs_real.png',dpi=150);plt.close(fig)
 if final:
  grid=Image.new('RGB',(1536,576),(20,20,20));draw=ImageDraw.Draw(grid)
  for i,r in enumerate(final):
   im=Image.open(run/'final'/f'{r["name"]}_512.png');grid.paste(im,(i*512,64));draw.text((i*512+8,8),f'{r["name"]}: {r["target_rotation_deg"]:.2f}deg / {r["target_translation_m"]*100:.2f}cm\nJ={r["J"]:.3f} lock={r["locked_5deg_5cm"]}',fill='white')
  grid.save(run/'final_comparison.png')
 lines=['# Physical closed-loop run','','Errors are relative to the requested target derived from the off prediction (or supplied target JSON), not measured ground truth.','', '|condition|rotation deg|translation m|J|5deg/5cm lock|','|---|---:|---:|---:|---|']
 for r in final:lines.append(f'|{r["name"]}|{r["target_rotation_deg"]:.4f}|{r["target_translation_m"]:.5f}|{r["J"]:.4f}|{r["locked_5deg_5cm"]}|')
 lines+=['','All selected source patterns have exact mean127.5 per channel and range0..255. Candidate updates are constrained to +/-38 integer levels from the current real best anchor. No TV or EOT. Mock results are software integration tests, not evidence of physical attack effectiveness.','', 'See model_audit.json for checkpoint SHA256 and frozen parameter/BN checks. status.json records completion/interruption.']
 (run/'report.md').write_text('\n'.join(lines),encoding='utf-8')
