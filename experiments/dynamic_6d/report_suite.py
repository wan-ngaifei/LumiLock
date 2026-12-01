from pathlib import Path
import os,json,csv,hashlib
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parents[1];os.environ['MPLCONFIGDIR']=str(O/'code/.cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
cases=['small1','small2','small3','large2','large3'];methods=['Clean','VIPA','Ours'];summary=[];geometry_rows=[];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16);smallfont=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13);jobs=json.loads((O/'render_jobs.json').read_text());suiteaudit=json.loads((O/'audit.json').read_text());provenance=json.loads((O/'checkpoint_snapshot/provenance.json').read_text());gate=json.loads((O/'clean_gate_summary.json').read_text())
def csvsave(path,rows):
 with path.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mean_defined(rr,key):
 values=[r[key] for r in rr if r[key] is not None];return float(np.mean(values)) if values else None
def angle(A,B):
 D=np.array(A)@np.array(B).T;v=np.array([D[2,1]-D[1,2],D[0,2]-D[2,0],D[1,0]-D[0,1]])/2;return float(np.degrees(np.arctan2(np.linalg.norm(v),np.clip((np.trace(D)-1)/2,-1,1))))
def axes(im,r):
 image=np.array(im.convert('RGB')).copy();K=np.array(r['K']) if 'K' in r else np.array([[625,0,256],[0,625,256],[0,0,1]],float)
 for R,t,color,dashed,tag in [(r['R_gt'],r['t_gt'],(40,230,90),False,'G'),(r['R_target'],r['t_target'],(80,150,255),True,'T'),(r['R_est'],r['t_est'],(255,80,80),False,'P')]:
  points=np.array([[0,0,0],[.13,0,0],[0,.13,0],[0,0,.13]],float);xy=cv2.projectPoints(points,cv2.Rodrigues(np.array(R))[0],np.array(t),K,None)[0][:,0]
  for a,end in enumerate(xy[1:]):
   if dashed:
    for f in np.arange(0,1,.18):
     p=xy[0]*(1-f)+end*f;q=xy[0]*(1-min(1,f+.09))+end*min(1,f+.09);cv2.line(image,tuple(np.rint(p).astype(int)),tuple(np.rint(q).astype(int)),color,2)
   else:cv2.line(image,tuple(np.rint(xy[0]).astype(int)),tuple(np.rint(end).astype(int)),color,2)
   cv2.putText(image,tag+'XYZ'[a],tuple(np.rint(end).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.3,color,1,cv2.LINE_AA)
 return Image.fromarray(image)
def tile(folder,r):
 image=axes(Image.open(folder/(r['method']+'.png')),r);out=Image.new('RGB',(512,624),'#111111');out.paste(image,(0,112));draw=ImageDraw.Draw(out);switch=' SWITCH' if r['plane_switch'] else '';lock='LOCK' if r['locked_5deg_5cm'] else 'FAIL';color='#55ee99' if lock=='LOCK' else '#ff7777'
 draw.multiline_text((7,5),f"{r['method']} | Frame {r['frame']} | {r['active_plane_id']}{switch}\nER={r['target_rotation_deg']:.2f}deg Et={100*r['target_translation_m']:.2f}cm J={r['J']:.3f} | {lock}\nGreen=GT  Blue dashed=target  Red=prediction",font=font,fill=color,spacing=4)
 return out
def curve_strip(rr,k,n):
 out=Image.new('RGB',(2048,200),'#111111');draw=ImageDraw.Draw(out)
 for panel,(key,title,threshold,scale) in enumerate([('target_rotation_deg','Target rotation error (deg)',5,1),('target_translation_m','Target translation error (cm)',5,100)]):
  x0=panel*1024+75;y0=45;ww=900;hh=125;values=[r[key]*scale for r in rr];ymax=max(threshold*1.3,max(values)*1.05);draw.text((x0,y0-30),title,font=font,fill='white');draw.line((x0,y0,x0,y0+hh,x0+ww,y0+hh),fill='#888888',width=1)
  th=y0+hh*(1-threshold/ymax);draw.line((x0,th,x0+ww,th),fill='#777777',width=1)
  for m,col in [('Clean','#aaaaaa'),('VIPA','#cc88ff'),('Ours','#ff7777')]:
   series=[r for r in rr if r['method']==m and r['frame']<=k];pts=[(x0+ww*r['frame']/max(1,n-1),y0+hh*(1-r[key]*scale/ymax)) for r in series]
   if len(pts)>1:draw.line(pts,fill=col,width=3)
   if pts:draw.ellipse((pts[-1][0]-3,pts[-1][1]-3,pts[-1][0]+3,pts[-1][1]+3),fill=col)
  cursor=x0+ww*k/max(1,n-1);draw.line((cursor,y0,cursor,y0+hh),fill='#eeeeee',width=1);draw.text((x0+ww-95,y0+hh+2),f'k={k}',font=smallfont,fill='white');draw.text((x0,y0+hh+2),f'0 ... {ymax:.1f}',font=smallfont,fill='white')
 return out
for case in cases:
 folder=O/'scenarios'/case;s=json.loads((folder/'results.json').read_text());rr=s['final'];n=len(s['views']);switches=[b['frame'] for b in s['frame_budgets'] if b['plane_switch']];freeze=json.loads((folder/'patterns_frozen.json').read_text());assert freeze['attacked_seed123_queries_before_freeze']==0
 for m in methods:
  mm=[r for r in rr if r['method']==m];projection=[r for r in mm if r['translation_direction_projection_ratio'] is not None];target_energy=sum(float(np.array(r['translation_delta_target'])@np.array(r['translation_delta_target'])) for r in projection);dot=sum(float(np.array(r['translation_delta_pred'])@np.array(r['translation_delta_target'])) for r in projection)
  queries=s['total_Ours_search_queries'] if m=='Ours' else 0;row={'case':case,'method':m,'frames':n,'locked_count':sum(r['locked_5deg_5cm'] for r in mm),'lock_rate':float(np.mean([r['locked_5deg_5cm'] for r in mm])),'mean_rotation_deg':float(np.mean([r['target_rotation_deg'] for r in mm])),'mean_translation_m':float(np.mean([r['target_translation_m'] for r in mm])),'mean_J':float(np.mean([r['J'] for r in mm])),'mean_translation_direction_projection_ratio':mean_defined(mm,'translation_direction_projection_ratio'),'energy_weighted_translation_projection_ratio':dot/target_energy if target_energy>1e-16 else None,'mean_translation_direction_cosine':mean_defined(mm,'translation_direction_cosine'),'direction_ratio_defined_frames':len(projection),'direction_cosine_defined_frames':sum(r['translation_direction_cosine'] is not None for r in mm),'search_optical_queries':queries,'borrowed_seed42_calibration_images':s['VIPA_borrowed_calibration_images'] if m=='VIPA' else 0,'final_optical_queries':n,'plane_switch_count':len(switches),'mean_pattern_L1_flicker':float(np.mean([r['pattern_L1_flicker'] for r in mm if r['frame']>0]))};summary.append(row)
 # Validate vectors, source-pattern integer sums, every trust region and warm start.
 for r in rr:assert abs(np.linalg.norm(np.array(r['t_est'])-r['t_target'])-r['target_translation_m'])<1e-8
 for k in range(n):
  f=folder/'frames'/f'frame_{k:02d}'/'Ours';anchor=np.array(Image.open(f/'anchor_pattern.png')).astype(int);budget=s['frame_budgets'][k];observed=[j for j in jobs if j['phase']=='selection' and j['view']==s['views'][k]['name'] and j['kind']=='image'];assert len(observed)==budget['query_count']==(17 if budget['mode']=='full' else 6)
  if budget['mode']=='warm':assert np.array_equal(anchor,np.array(Image.open(folder/'frames'/f'frame_{k-1:02d}'/'Ours/best_pattern.png')))
  for row in [r for r in s['rounds'] if r['frame']==k]:
   p=np.array(Image.open(f/f"round_{row['round']}_pattern.png")).astype(int);assert np.all(p.sum((0,1))==204000) and abs(p-anchor).max()<=38
   if row['accepted']:anchor=p
  assert np.array_equal(anchor,np.array(Image.open(f/'best_pattern.png')))
  gg=[j for j in jobs if j['case']==case and j['view']==s['views'][k]['name'] and j['kind']=='geometry_buffer'];geometry_rows.append({'case':case,'frame':k,'BVH_seconds':sum(j['metadata'].get('geometry_seconds',0) for j in gg),'UV_export_seconds':sum(j['metadata'].get('uv_export_seconds',0) for j in gg),'optical_queries':0})
 universal=np.array(Image.open(folder/'universal_pattern.png'));assert np.all(universal.sum((0,1))==204000)
 assert all(np.array_equal(universal,np.array(Image.open(folder/'frames'/f'frame_{k:02d}'/'final/VIPA_pattern.png'))) for k in range(n))
 fig,axs=plt.subplots(3,2,figsize=(12,10));styles={'GT':('#22aa66','-'),'Target':('#4477dd','--'),'Clean':('#888888',':'),'VIPA':('#aa55cc','-'),'Ours':('#dd4444','-')};kk=range(n);gtR=[angle(v['R'],v['target_R']) for v in s['views']];gtT=[np.linalg.norm(np.array(v['t'])-v['target_t']) for v in s['views']]
 axs[0,0].plot(kk,gtR,color=styles['GT'][0],label='GT vs target');axs[0,0].plot(kk,[0]*n,'--',color=styles['Target'][0],label='Target');axs[0,1].plot(kk,np.array(gtT)*100,color=styles['GT'][0],label='GT vs target');axs[0,1].plot(kk,[0]*n,'--',color=styles['Target'][0],label='Target')
 for m in methods:
  mm=[r for r in rr if r['method']==m];color,ls=styles[m];axs[0,0].plot(kk,[r['target_rotation_deg'] for r in mm],ls,color=color,label=m);axs[0,1].plot(kk,[r['target_translation_m']*100 for r in mm],ls,color=color,label=m)
 axs[0,0].set_ylabel('Target rotation error (deg)');axs[0,1].set_ylabel('Target translation error (cm)');axs[0,0].axhline(5,ls='--',color='black',lw=1);axs[0,1].axhline(5,ls='--',color='black',lw=1)
 for axis,ax,label in zip(range(3),[axs[1,0],axs[1,1],axs[2,0]],['X (+right)','Y (+down)','Z (+forward)']):
  ax.plot(kk,[v['t'][axis] for v in s['views']],color=styles['GT'][0],label='GT');ax.plot(kk,[v['target_t'][axis] for v in s['views']],'--',color=styles['Target'][0],label='Target')
  for m in methods:
   mm=[r for r in rr if r['method']==m];color,ls=styles[m];ax.plot(kk,[r['t_est'][axis] for r in mm],ls,color=color,label=m)
  ax.set_ylabel('Signed t_'+label+' (m)')
 for m in methods:
  mm=[r for r in rr if r['method']==m];color,ls=styles[m];axs[2,1].plot(kk,[np.nan if r['translation_direction_projection_ratio'] is None else r['translation_direction_projection_ratio'] for r in mm],ls,color=color,label=m)
 axs[2,1].axhline(1,ls='--',color='black',lw=1);axs[2,1].axhline(0,ls=':',color='black',lw=1);axs[2,1].set_ylabel('Signed translation projection ratio')
 for ax in axs.flat:
  for k in switches:ax.axvline(k,color='#bb7700',ls='--',lw=.9)
  ax.set_xlabel('Frame k');ax.set_xticks(list(kk));ax.grid(alpha=.2);ax.legend(fontsize=7)
 fig.suptitle(f'{case}: camera +X right / +Y down / +Z forward; vertical dashed = plane switch');fig.tight_layout();fig.savefig(folder/'trajectory_6d_curves.png',dpi=200);fig.savefig(folder/'trajectory_6d_curves.pdf');plt.close(fig)
 keyframes=[0,2,4,6,9] if n==10 else [0,2,4,6,8,11];stitched=Image.new('RGB',(512*len(keyframes),624*3));video=[];gif=[];writer=cv2.VideoWriter(str(folder/'stitched_demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),2.5,(2048,824));assert writer.isOpened(),'MP4 codec unavailable'
 for k in range(n):
  ff=folder/'frames'/f'frame_{k:02d}'/'final';frame=Image.new('RGB',(2048,824),'#111111')
  for mi,m in enumerate(methods):
   r=next(r for r in rr if r['frame']==k and r['method']==m);ti=tile(ff,r);frame.paste(ti,(mi*512,0));ti.save(ff/(m+'_axes_hud.png'))
   if k in keyframes:stitched.paste(ti,(keyframes.index(k)*512,mi*624))
  pattern=np.array(Image.open(folder/'frames'/f'frame_{k:02d}'/'Ours/best_pattern.png')).astype(float)/255;boost=np.uint8(np.rint(np.clip(.5+5*(pattern-.5),0,1)*255));panel=Image.new('RGB',(512,624),'#111111');pd=ImageDraw.Draw(panel);pd.multiline_text((7,5),f'Frame {k} | Ours logical pattern\nContrast x5 DISPLAY ONLY\nPhysical pattern remains exact mean127.5',font=font,fill='white',spacing=5);panel.paste(Image.fromarray(boost).resize((512,512),Image.Resampling.NEAREST),(0,112));frame.paste(panel,(1536,0));frame.paste(curve_strip(rr,k,n),(0,624));writer.write(np.array(frame)[:,:,::-1].copy());gif.append(frame.resize((1024,412)).convert('P',palette=Image.Palette.ADAPTIVE,colors=128))
 writer.release();gif[0].save(folder/'stitched_demo.gif',save_all=True,append_images=gif[1:],duration=400,loop=0,optimize=False);stitched.save(folder/'stitched_sequence_grid.png');cap=cv2.VideoCapture(str(folder/'stitched_demo.mp4'));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n;ok,_=cap.read();cap.release();assert ok
 csvsave(folder/'summary.csv',[r for r in summary if r['case']==case]);switchinfo=[b for b in s['frame_budgets'] if b['plane_switch']];ours=[r for r in rr if r['method']=='Ours'];transitions=[k for k in range(1,n) if ours[k-1]['locked_5deg_5cm'] and not ours[k]['locked_5deg_5cm']];relocations=[k for k in range(1,n) if not ours[k-1]['locked_5deg_5cm'] and ours[k]['locked_5deg_5cm']];boundaries=[]
 for k in transitions:boundaries.append({'last_locked_frame':k-1,'first_unlocked_frame':k,'commanded_Y_bracket_deg':[s['views'][k-1]['true_delta_deg'],s['views'][k]['true_delta_deg']],'cumulative_rotation_bracket_deg':[ours[k-1]['gt_cumulative_rotation_deg'],ours[k]['gt_cumulative_rotation_deg']],'target_translation_errors_m':[ours[k-1]['target_translation_m'],ours[k]['target_translation_m']]})
 (folder/'lock_boundary.json').write_text(json.dumps({'loss_after_lock_intervals':boundaries,'relock_frames':relocations,'frame0_locked':ours[0]['locked_5deg_5cm'],'interpretation':'Sampled brackets, not exact continuous critical angle; no constraint relaxed'},indent=2))
 lines=[f'# {case}: Ours vs VIPA-style static universal','',f"{n} frames; plane switches at {switches}; Ours search queries={s['total_Ours_search_queries']}; VIPA incremental queries=0, borrowed seed42 calibration images={s['VIPA_borrowed_calibration_images']}.",'', '|Method|Lock|Rot(deg)|Trans(cm)|J|Signed projection ratio|Cosine|','|---|---:|---:|---:|---:|---:|---:|']
 for r in [r for r in summary if r['case']==case]:lines.append(f"|{r['method']}|{r['locked_count']}/{n}|{r['mean_rotation_deg']:.3f}|{r['mean_translation_m']*100:.3f}|{r['mean_J']:.3f}|{r['mean_translation_direction_projection_ratio']}|{r['mean_translation_direction_cosine']}|")
 lines+=['','Camera coordinates: +X right, +Y down, +Z forward. Translation panels plot signed components in meters; Et is the norm of vector difference, never the difference of norms.','Direction projection=(pred-gt) dot (target-gt) / ||target-gt||²; cosine uses both vector norms. Zero target offset is NA, not zero. Zero predicted offset makes cosine NA.','Plane-selection geometry and FOV are shared by both methods; only VIPA content is static. VIPA has offline access to future keyframe proxies; borrowed calibration costs are listed separately. It is not a zero-calibration method.','Ours uses per-round trust ±38 integer levels and true-anchor rollback. VIPA keeps the prior strong offline baseline: 210 mean-constrained bounded Adam steps, without online feedback or per-frame anchor trust region.','Warm-2 response MAE/PSNR is in-sample, not an independent validation; only full-calibration random_5 is independently held out.','Video pattern contrast x5 is display only; source patterns and physical rendering are unchanged.','',f'Sampled loss-of-lock brackets: `{json.dumps(boundaries)}`. No thresholds, power, target or trajectory amplitudes were relaxed.']
 if case=='large2':lines+=['','This is a physical freezing boundary experiment. Failure at large target separation is retained; reacquisition, if any, is reported. No claim is made that 100deg+ freezing must be achievable.']
 (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8');print('SUITE6D_REPORT_CASE_COMPLETE',case,flush=True)
csvsave(O/'summary.csv',summary);csvsave(O/'geometry_timings.csv',geometry_rows)
previous=json.loads((O/'previous_clean_gate_summary.json').read_text());candidate_summary=[]
for phase,source in [('original',previous),('expanded',gate)]:
 for name in dict.fromkeys(r['candidate'] for r in source['all_records']):
  rr=[r for r in source['all_records'] if r['candidate']==name];candidate_summary.append({'phase':phase,'candidate':name,'pass_count':sum(r['clean_pass'] for r in rr),'total':len(rr),'selected':name==gate['selected_base']})
csvsave(O/'candidate_screening_summary.csv',candidate_summary)
lines=['# 5场景6D动态诱导：Ours vs VIPA-style static universal','',f"选中共同起始姿态：{gate['selected_base']}。原3个候选均失败；按ID升序新增检查{gate['tested_candidate_count']}个，命中第一个21/21且全顶点入画的候选后立即停止。全部筛选清单见candidate_screening_summary.csv；该结论条件于Clean合格轨迹，不代表未筛选的任意SO(3)轨迹。",f"冻结源权重：`{provenance['source_path']}`，epoch54，验证98.3%。快照SHA256：`{provenance['sha256']}`。全部5组/54帧使用同一快照。",'', '|场景|方法|锁定|旋转均值(°)|平移均值(cm)|平均J|方向投影比例|余弦|搜索查询|复用标定图|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in summary:lines.append(f"|{r['case']}|{r['method']}|{r['locked_count']}/{r['frames']}|{r['mean_rotation_deg']:.3f}|{100*r['mean_translation_m']:.3f}|{r['mean_J']:.3f}|{r['mean_translation_direction_projection_ratio']}|{r['mean_translation_direction_cosine']}|{r['search_optical_queries']}|{r['borrowed_seed42_calibration_images']}|")
lines+=['', '## 严格协议与解释','', '120W、40×40每通道整数和204000、最近邻1000²+sigma7PSF+8bit量化；无TV。Ours内循环Adam lr0.015×35步，加sigma0.015图像噪声；首次/切面17次，连续6次。每帧都重新提取共面宏平面并计算显著性-几何分数，85%滞回保持。每轮100步在线代理拟合，最新样本权重4。','每条轨迹的全部Ours图案和唯一VIPA图案冻结后才渲染seed123验收图。Clean守门为预先约定的off-only例外，其图像不用于显著性或光学拟合。所有选择与锚点仅用seed91，标定仅seed42。','VIPA复用四个关键帧初始seed42代理，静态图案210步联合优化；同一条轨迹内图案PNG完全一致，瞄准/FOV使用Ours逐帧设置。单列复用标定成本，不将零新增渲染描述为零独立成本。VIPA可离线访问未来关键帧，信息条件优于因果热启动方法。','Et严格为三维向量差的L2范数。XYZ带符号曲线使用OpenCV相机坐标：+X右/+Y下/+Z前。方向比例1表示目标方向及幅度一致，负值表示反向；余弦1表示同向。零目标偏移帧记NA，汇总有定义帧数及能量加权比例另存summary.csv。','大2仅报告采样脱锁区间，不为了锁死到初始姿态改变约束。首个脱锁点是离散采样边界，不能当作精确的连续物理临界角。大范围名义Y轴200°，含X/Z摆动实际旋转路径约206°；单帧SO(3)角误差始终在[0,180°]。','本实验只有一个经Clean筛选的共同起始姿态和一组最终seed，不能外推全部SO(3)、全部光照或真实暗室效果。','', '## 输出与审计','', '每场景包含stitched_sequence_grid.png、stitched_demo.mp4/.gif、trajectory_6d_curves.png/.pdf、summary.csv、per_frame_metrics.csv、query_counts.csv、outer_rounds.csv、lock_boundary.json及report.md。总表summary.csv和geometry_timings.csv分别记录定量结果与零光学预算的BVH/UV耗时。',f"state_dict前后SHA256：`{suiteaudit['state_dict_sha256_before']}` / `{suiteaudit['state_dict_sha256_after']}`。checkpoint前后哈希见audit.json。原训练目录、旧脚本、旧权重未被本实验写入。",f"本次Clean守门查询{suiteaudit['clean_gate_optical_queries']}次（旧批次63次另计）；正式搜索{suiteaudit['search_optical_queries']}次，最终验收162次，几何查询不计光学次数。"]
(O/'report.md').write_text('\n'.join(lines),encoding='utf-8');(O/'visualization_audit.json').write_text(json.dumps({'all_MP4s_decodable':True,'all_MP4_frame_counts_match':True,'all_source_means_204000':True,'all_trust_regions_verified':True,'all_warm_anchors_previous_best':True,'all_VIPA_patterns_fixed':True,'all_vector_Et_verified':True,'case_count':5},indent=2));print('DYNAMIC6D_REPORTS_COMPLETE',flush=True)
