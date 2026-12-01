# LumiLock

基于物理光学投影的航天器6D定向位姿诱导研究工程，包含Blender仿真、冻结RGB位姿网络、在线光学代理、共面宏平面自适应瞄准，以及可离线联调的暗室硬件闭环。

Git仓库只分发源码、配置模板和少量自检元数据。**模型权重、Blender场景、CAD、渲染数据集、实验输出及Python运行环境均不随仓库上传。**

## 目录

```text
configs/                         可移植JSON配置模板
experiments/dynamic_6d/           五场景轨迹、Clean守门、动态/通用图案对比
experiments/resolution_ablation/  五档逻辑分辨率消融
simulation/                      Blender光源投影与场景辅助函数
training/                        HIL v3全SO(3)数据生成、EMA训练与续训入口
hil_physical_pipeline/           相机、投影屏、Gray-code标定、在线代理、mock
  models/                        相机/关键点、小型自检图及权重清单
  vendor/spnv2/                  保留MIT许可的上游网络源码
models/manifest.json             外部权重的epoch与SHA256
assets/metadata/                 轻量坐标参考元数据
scripts/audit_repository.py      Git暂存区大小、类型和敏感信息检查
docs/PORTABILITY.md              路径与发布副本变更清单
```

本地历史`work/`脚本、`runs/`、`outputs/`仍保留，但被Git忽略。

## 环境

Python 3.12；已验证的网络版本为PyTorch 2.8.0 / torchvision 0.23.0。Blender仿真使用4.5 LTS、Cycles、OptiX兼容GPU。Blender的`bpy`由Blender解释器提供，不通过普通pip安装。

优先复用已有GPU环境，不需要为本项目升级驱动或CUDA。新环境示例：

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

GPU机器应先根据现有驱动安装对应的PyTorch发行包；CPU环境可运行默认mock和轻量自检。`hil_physical_pipeline/python.cmd`仅用于已有本地便携环境，不是Git克隆后的必需入口。

## 无硬件自检与mock

从仓库根目录执行：

```bash
python hil_physical_pipeline/selfcheck.py
python hil_physical_pipeline/run_physical_attack.py --mock --rounds 3 --runs_dir runs/hil_mock
python -m unittest discover -s tests -v
```

默认mock使用软件光学响应器和明确标记的解析测试模型，不访问相机或副屏，也不证明真实网络攻击有效。若已有外部权重，可用`--mock --mock_real_model --checkpoint models/spnv2_expanded_best_ema.pt`验证真实冻结网络接口。

## Blender动态仿真

准备以下外部资产，并复制配置模板为本地配置：

|模板路径|要求|
|---|---|
|`assets/scenes/hil_v3_clean.blend`|已按米缩放的HIL v3哑光场景；包含`HIL_Satellite`、其子网格、512相机、单个`DistantSun`，纯黑背景|
|`assets/metadata/test_labels.json`|原独立测试集标签；每项至少含`name,R,t,K,bbox,light`，light含`toward_sun_world,energy`|
|`models/spnv2_expanded_best_ema.pt`|与manifest一致的第54轮EMA；本仓库不提供权重下载|
|Blender可执行文件|加入PATH，或在配置中填写`blender_executable`|

保留的`assets/metadata/reference_zero_pose.json`对应当前HIL v3相机/目标参考关系；更换场景时必须重新导出，不能直接沿用。

```bash
python experiments/dynamic_6d/launch.py --config configs/dynamic_6d.example.json --validate-only
python experiments/dynamic_6d/launch.py --config configs/dynamic_6d.example.json --detach
```

启动器新建`runs/dynamic_6d_suite_<UTC时间戳>/`、复制运行源码与只读权重快照，绝不覆盖旧run。普通运行不带`--detach`即可。资产缺失或SHA256不符时会在渲染前报错。

协议：120W；40×40逻辑图案每通道整数和204000；最近邻1000²、sigma7 PSF及8bit量化。Ours逐帧提取共面宏平面、自适应FOV和85%滞回；首次/切面17次查询，连续帧6次；输入噪声sigma0.015、无TV、±38整数级信赖域。VIPA-style是同一瞄准/FOV下的一张离线固定图案，210步多关键帧联合优化，单列其复用标定成本。

Clean先检查固定候选池；找不到完整21/21合格轨迹时自动停止，不删帧、不缩小轨迹、不放宽5°/5cm门槛。seed42标定、seed91筛选；每条轨迹全部图案冻结后才做seed123验收。预先约定的Clean off-only守门与攻击优化隔离。

输出含逐帧CSV、方向指标、平面切换、查询预算、冻结审计、三行拼图、MP4/GIF和带符号XYZ曲线。平移统一用OpenCV相机坐标：+X右、+Y下、+Z前，`Et=||t_pred-t_target||₂`。大范围动→静属于物理边界测试，允许如实脱锁。

同一物理条件下的10/20/40/50/100分辨率消融：

```bash
python experiments/dynamic_6d/launch.py --experiment resolution_ablation --config configs/resolution_ablation.example.json --validate-only
python experiments/dynamic_6d/launch.py --experiment resolution_ablation --config configs/resolution_ablation.example.json --detach
```

此入口使用保留的三个静态视角轻量元数据，各分辨率独立标定；每组17次搜索查询，全部15张图案冻结后才做seed123验收。权重、场景、PSF和相机约束与动态管线一致。

## 训练与断点恢复

训练代码复用已验证的512网络、损失和EMA公式，参数通过run配置读取。渲染与训练是独立显式命令；**续训不会重新渲染**。

```bash
python training/run.py prepare --config configs/training.example.json --run-dir outputs/my_training
python training/run.py render --run-dir outputs/my_training
python training/run.py train --run-dir outputs/my_training --model spnv2
python training/run.py train --run-dir outputs/my_training --model spnv2 --resume outputs/my_training/training/spnv2/resume_latest.pt
```

请先审阅配置中的数据量和初始化权重；默认模板不是轻量演示。`render`需要外部米制HIL v3场景；`train`需要已完成数据集及相机/关键点元数据。ResNet50初始化还需要将官方ImageNet权重单独放入该run的`assets/`。`--dry-run`可检查命令而不执行。

每轮保存模型、EMA、优化器、调度器、AMP scaler、epoch及随机状态。验证集选择`best_ema.pt`；完整断点为`resume_latest.pt`。训练数据不能混入验证/测试样本。这里的训练入口不自动打开测试集；正式测试应在冻结验证最优模型后单独执行并记录。

## 暗室硬件

Epson CH-TW5200使用1920×1080扩展屏，默认居中1080²投影ROI；实体相机需固定曝光、增益、白平衡和对焦。真实相机内参必须标定并匹配512输入FOV，中心裁剪不能代替相机标定。

```bash
# Windows；先仅标定，检查构图与显色
python hil_physical_pipeline/run_physical_attack.py --model spnv2 --checkpoint models/spnv2_expanded_best_ema.pt --camera_backend dshow --monitor_index 1 --rounds 0 --runs_dir runs/hil_real
# 硬件/姿态/采集参数不变时复用标定
python hil_physical_pipeline/run_physical_attack.py --model spnv2 --checkpoint models/spnv2_expanded_best_ema.pt --camera_backend dshow --monitor_index 1 --skip_calib --rounds 8 --runs_dir runs/hil_real
```

Ctrl+C或投影窗口q/Esc安全退出并保留黑屏；详见[暗室操作说明](hil_physical_pipeline/README.md)。无外部真值时，物理闭环的目标来自off预测，只能报告模型预测诱导效果，不能冒充实测6D精度。

## 提交前检查

先检查`.gitignore`，然后只暂存源码和模板：

```bash
git add .gitignore .gitattributes README.md requirements.txt THIRD_PARTY_NOTICES.md configs experiments simulation training hil_physical_pipeline models assets scripts tests docs
python scripts/audit_repository.py --report publication_audit/pre_commit.json
git status --short
```

检查脚本读取真实Git索引blob，报告最大10个文件、文件类型、超过10MiB的文件和敏感信息疑点；不打印命中的秘密值。启发式扫描不构成绝对的无泄露保证。运行目录和权重不应通过`git add -f`绕过忽略规则。

上游许可及外部资产边界见[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本仓库没有分发私钥、服务器连接配置或访问Token。
