# 暗室物理闭环：40×40 投影 → 相机 → 在线代理 → 白盒位姿优化

该模块不调用 Blender、不导入训练脚本。Git版本只包含源码和轻量自检素材，不分发Python运行环境或模型权重。先按仓库根README安装依赖，再将已验证权重放到本目录的models/，或使用`--checkpoint`指定；SPNv2 MIT许可源码保留在vendor/。CUDA 电脑可另建环境安装 `requirements.txt` 中对应版本的 GPU PyTorch，使用 `python` 替换下面的 `python.cmd`；不需要升级现有驱动。

## 现场操作清单

1. 接 HDMI 和相机 USB，把 Windows 设为**扩展屏**，投影屏输出 **1920×1080、系统缩放 100%**。副屏默认索引 1。关闭通知、屏保和自动休眠；投影仪预热、手动对焦，固定亮度、颜色与几何校正设置，关闭动态亮度/自动光圈等会随画面变化的功能（若菜单提供）。先固定卫星姿态、相机和投影仪，再标定。
2. 在相机驱动中确认自动曝光、自动白平衡、自动增益、自动对焦均已关闭。程序会尝试关闭可由 OpenCV 控制的项目，并记录**请求值、驱动是否接受、读回值**；读回值不等于独立测量，OpenCV **没有通用自动增益开关**，这项需驱动/SDK 手动关闭。曝光单位由设备决定，`-6` 仅是部分 UVC 相机的示例，不能直接照搬。看 `camera_settings.json` 和终端日志核实。
3. 在 PowerShell 进入本目录，先执行离线检查，再做一轮现场标定/构图检查：

```powershell
cd hil_physical_pipeline
python selfcheck.py --real_models --device cpu
python run_physical_attack.py --mock --rounds 3

# 真实硬件，只标定和拍 off/gray/best 对比，不做优化
python run_physical_attack.py --model spnv2 --monitor_index 1 --camera_index 0 --camera_backend dshow --rounds 0
```

4. 检查最新 `runs/<UTC时间戳>/` 的 `baseline/*_raw.png`、`*_512.png`、`calibration/calibration_debug.png`、`calibration_metrics.json`。debug 从左至右为**有效掩码、UV、独立验证重建、残差热图**。有效区域应落在卫星受光面，不应覆盖整个黑背景；高光不能大面积剪裁，代理 MAE/PSNR 应结合图像判断。调曝光、构图或 ROI 后，必须重新标定。
5. 构图通过后，在不移动任何设备或模型的前提下启动 8 轮正式闭环：

```powershell
python run_physical_attack.py --model spnv2 --monitor_index 1 --camera_index 0 --camera_backend dshow --skip_calib --target_dy_deg 10 --rounds 8

# 同一静态场景，更换目标角度；保持相机参数与上次完全一致
python run_physical_attack.py --model spnv2 --camera_backend dshow --skip_calib --target_dy_deg 15

# 换网络：使用本目录中记录来源和 SHA256 的 ResNet-50 权重快照
python run_physical_attack.py --model resnet50 --camera_backend dshow --skip_calib --target_dy_deg 10
```

退出：终端 **Ctrl+C**，或投影窗口获得焦点后按 **q / Esc**。已完成轮次和当前最佳图案保留，退出独占全屏后会留下无边框纯黑保护窗口，避免亮桌面重现；最后关闭投影仪输出/启用硬件遮光后，再在黑窗口按 Esc 关闭。`--no_black_guard` 可关闭保黑机制，但关闭窗口后会回到桌面。相机 SDK 长时间阻塞时，按键只能在该次采集返回后处理。

## 常用调参

|参数|默认|现场用途|
|---|---|---|
|`--monitor_index`|1|SDL 显示屏索引；不要误投到主屏|
|`--proj_roi x y w h`|420 0 1080 1080|1920×1080 内的投影方形/矩形落点；其余纯黑。改变后重新标定|
|`--settle_ms`|400|投影换帧稳定时间；有拖影或相机拍到旧图时提高|
|`--camera_index / --camera_backend`|0 / auto|Windows 可试 dshow、msmf；Linux 可用 v4l2|
|`--exposure / --gain / --white_balance / --focus`|未指定|传递给驱动的手动设置；具体单位依设备日志核对|
|`--camera_width / --camera_height`|驱动默认|原始采集分辨率。驱动实际值会记录|
|`--cam_roi x y w h`|中心最大正方形|相机原图裁剪后缩放到 512×512；改变后重新标定|
|`--flush_frames / --avg_frames`|3 / 3|丢弃旧帧、平均降噪；如相机链路缓冲较深，可增大 flush|
|`--gray_mode`|paired|24 张正反码稳健模式；single 为 12 张单码快速模式|
|`--response_threshold / --code_contrast_threshold`|0.035 / 0.012|归一化强度的响应/码差阈值；优先改善光照和曝光，再按噪声水平调整阈值|
|`--fit_steps / --refine_steps`|250 / 100|初始代理拟合 / 每轮在线更新步数|
|`--rounds / --inner_steps / --lr`|8 / 35 / 0.015|外循环 / 内循环 Adam；信任域固定每通道每像素 ±38 个整数级|
|`--skip_calib [目录]`|关闭|不加路径时选同 mock/real 模式最近标定；可显式传 `runs/.../calibration`|
|`--target_pose`|无|自定义 JSON：`{"R":[[...],[...],[...]],"t":[x,y,z]}`，OpenCV 相机坐标、米|
|`--checkpoint / --device`|本地模型快照 / 自动|自定义权重；CPU 可用，GPU 更适合现场快速迭代|

快速标定试验配置：

```powershell
python run_physical_attack.py --model spnv2 --camera_backend dshow --gray_mode single --settle_ms 150 --flush_frames 1 --avg_frames 1 --fit_steps 80 --rounds 0
```

快配置只在确认相机不读旧帧、投影稳定时使用。6-bit X + 6-bit Y 是 12 **位**；每位正反图共 **24 张**，加 9 级灰阶与 off/gray/6 随机图，共 **41 次采集**。400ms 稳定时间本身需 16.4s，另加采集/代理计算，默认不能保证 <20s。single 共29次采集；本机 mock 的快配置标定约7.4s，真实硬件需现场实测。mock 不执行400ms等待，其耗时不代表投影仪速度。

使用快配置标定后，`--skip_calib` 正式命令也须保留 `--flush_frames 1 --avg_frames 1` 等相同采集参数；程序会拒绝参数不一致的代理复用。

## 相机适配和模型定义

- 相机固定训练内参是 `K=[[625,0,256],[0,625,256],[0,0,1]]`。中心裁剪/缩放**不能自动校正真实内参**；请用标定板确定相机内参，通过镜头/裁剪匹配有效 FOV。裁剪 `(x,y,w,h)` 后，`fx'=fx*512/w, fy'=fy*512/h, cx'=(cx-x)*512/w, cy'=(cy-y)*512/h`。当前程序不声称已完成实体相机几何标定。
- `camera.py` 的 `CameraBase.capture()` 返回 `(raw_rgb, input_rgb512)`；替换工业相机 SDK 时保持该接口，并在 SDK 内关闭所有自动项/实现硬件触发。`ProjectorBase` 提供 `show`、`show_raw`、`show_black`。
- 模型直接吃512 RGB Tensor，STE仅处理8bit量化，预处理和原推理接口已对齐。全部参数/BN冻结，允许输入梯度。每次结束检查全state_dict和checkpoint前后SHA256。
- 目标默认是 off **预测**的 `R0 @ Ry(+delta)`、`t0`，不是实测真值。`J=旋转误差/5°+平移误差/0.05m`。没有外部真值时，锁定指标只能表述为“对指定模型预测目标的偏移”，不能直接宣称真实姿态精度。
- 每个40×40攻击/灰场图案每通道整数和严格204000，即均值127.5；标定灰阶与码图是辨识信号，不受攻击图案均值限制。无TV、无EOT。每轮以真实最佳锚点出发，拒绝较差候选并重新显示锚点；最新实拍在100步代理更新中权重4。`random_5` 从未用于拟合。
- `--skip_calib` 检查硬件/裁剪/手动曝光配置一致，并重新拍灰场验证漂移；超过 `--reuse_max_mae .04` 则拒绝继续。物体姿态或光照变化后仍应重新标定，配置一致并不保证场景未变。

## 权重与联调记录

`models/manifest.json` 记录仓库相对制品来源路径、验证指标、拷贝时训练完成状态和 SHA256。SPNv2 为完成训练的第143轮最佳EMA，SHA256 `5a1a7b4fb43b0af1662a9247109a3254dc9fc1c45efb37142672f5bfcd09a158`。ResNet-50 为拷贝时第85轮验证最优快照，拷贝时训练尚未结束；没有把它冒充最终独立测试结果。两个适配器都已验证输入梯度有效和权重/BN不变。

- 本机 Windows CPU：mock 标定+3轮完成，ROI MAE0.00920、PSNR32.66dB；标定复用换15°目标完成；中断保黑检查通过。
- AutoDL：真实冻结SPNv2和ResNet-50都已配合软件光学响应器跑完3轮，使用 `--mock --mock_real_model`。SPNv2拒绝了三轮变差候选，验证了锚点回退；ResNet-50接受了候选，验证了更新分支。真实网络面对人工模拟图像的位姿结果不具备物理攻击有效性意义。
- `--mock` 默认用**可导解析测试模型**，避免无GPU时漫长等待；`--mock --mock_real_model` 才加载真实权重。mock 不访问真实摄像头或屏幕。附带的 mock_scene.png 仅用于模型接口自检，软件响应器不调用 Blender。

每轮保存逻辑图案、raw/512实拍、位姿JSON、内循环轨迹；根目录有 `outer_rounds.csv`、`proxy_vs_real.png`、`final_comparison.png`、`best_pattern.png`、`model_audit.json`、`status.json`。最终 off/gray/best 使用新采集，最佳图案在其之前冻结。时间戳为UTC，避免跨服务器时区混淆。

本次没有连接真实相机/投影屏；显示器选择、曝光参数是否被驱动真正执行、实际 optical lag、实物几何标定和物理攻击效果，仍需现场验证。
