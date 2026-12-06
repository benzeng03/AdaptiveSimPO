# 在 Google Cloud 上训练 AdaptiveSimPO

云上负责训练、偏好对打分和生成。GPT 判定要用本机的 Codex 桌面版，所以生成完要把结果下载回本机再判。（英文版见 `cloud/GUIDE.md`。）

整个流程分三处操作：

- **本机**：PowerShell，在仓库根目录下。
- **云主机**：通过 SSH 登录的 Linux 终端。
- **网页控制台**：<https://console.cloud.google.com>。

下面以一块 L4（24 GB 显存）为例。界面上的菜单名可能和这里写的略有不同。命令里的 `us-central1-a` 换成你的虚拟机实际所在的 zone。

---

## 1. 账号与额度（网页控制台）

1. **确认账号类型。** 免费试用（Free Trial）账号不能挂 GPU。要在 **Billing** 页面点 **Activate full account / 升级**，升级后剩下的试用额度仍然可用。如果你的额度来自课程或教育优惠券，挂在哪个结算账号上，项目就要关联到那个结算账号。
2. **新建一个项目**，比如 `simpo`，并确认它关联到有额度的结算账号。
3. **设置预算提醒。** 在 **Billing → Budgets & alerts** 里设一个金额，比如额度的 50% 和 90%，花到这个数时会发邮件提醒。提醒不会自动停止花费。
4. **启用 Compute Engine API。** 第一次打开 **Compute Engine** 时会提示启用。

## 2. 申请 GPU 配额（网页控制台）

新项目的 GPU 配额通常是 0，不申请就创建不了带 GPU 的虚拟机。

1. 打开 **IAM & Admin → Quotas & System Limits**。
2. 搜索 `GPUs (all regions)`，把上限申请为 **1**。
3. 再搜索 `NVIDIA L4 GPUs`，在你要用的区域申请 **1**；用 Spot 的话还要 `Preemptible NVIDIA L4 GPUs`。配额是按区域给的，换区域前先看那个区域的配额是不是 0。
4. 审批可能几分钟就通过，也可能要一两天，结果会发邮件通知。

## 3. 创建虚拟机（网页控制台）

**Compute Engine → VM instances → Create instance**：

| 设置 | 选择 |
|---|---|
| Name | `simpo-l4` |
| Region / Zone | 有 L4 的区域，比如 `us-central1`、`us-east1`、`us-east4`、`us-west1`、`us-west4` 下的某个 zone；提示 `ZONE_RESOURCE_POOL_EXHAUSTED` 或 “currently unavailable” 就换一个 zone |
| Machine configuration | **GPUs** → GPU type **NVIDIA L4**，数量 1；机型 **g2-standard-8**（8 vCPU、32 GB 内存） |
| Boot disk | 点 **Change** → Operating system 选 **Deep Learning on Linux** → 选 CUDA 版本最新的那个镜像；大小 **100 GB** |
| VM provisioning model | **Spot**（便宜约 2/3，但随时可能被回收），**On VM termination 选 Stop**；或 **Standard** |

其余保持默认，点 **Create**。

驱动的安装：
- **Deep Learning 镜像**：第一次 SSH 登录时会问是否安装 NVIDIA 驱动，输入 `y`，等几分钟。装完后运行 `nvidia-smi`，能看到 L4 就说明装好了。
- **普通 Ubuntu 镜像**：要按 Google 文档 “Install GPU drivers” 自己安装。

`nvidia-smi` 右上角会显示 `CUDA Version`：
- **13.0 或更高**：可以直接用默认的 PyTorch（cu130）。
- **低于 13.0**：第 5 步要换成对应的 PyTorch 索引，比如 `TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash cloud/setup.sh`。具体有哪些版本，以 pytorch.org 上列出的为准。

## 4. 上传代码和数据

### 连接方式（二选一）

- **浏览器 SSH**：在 VM 列表里点 **SSH** 按钮。窗口右上角有 **Upload file / Download file**，可以用来传文件。
- **本机 Google Cloud CLI**：安装 <https://cloud.google.com/sdk/docs/install>，然后运行 `gcloud init` 登录，并选择项目。之后可以这样登录：

```powershell
gcloud compute ssh <用户名>@simpo-l4 --zone us-central1-a
```

`<用户名>` 是浏览器 SSH 登录时的那个 Linux 用户，代码就放在它的家目录下。不写的话，gcloud 会用本机的 Windows 用户名登录，看不到那份代码。

### 取代码（云主机）

```bash
git clone https://github.com/benzeng03/AdaptiveSimPO.git
cd AdaptiveSimPO
```

以后代码有更新，在 `~/AdaptiveSimPO` 里运行 `git pull` 即可。

### 数据（云主机）

数据文件不在 git 里。把 UltraFeedback-binarized 的两个官方 Parquet 文件（[HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) 的 `train_prefs`、`test_prefs`）放进 `data/ultrafeedback_binarized/`。装好环境后（第 5 步）运行 `prepare_data.py`，它会写出训练 prompt 文件 `data/uf_train4096.jsonl` 和测试 prompt 文件 `data/uf_test2000.jsonl`。要在 Arena-Hard 上生成的话，还要把 `question.jsonl`（来自 `lm-sys/arena-hard-auto` 的 v0.1）放到 `data/arena-hard-v0.1/`。

从本机上传文件：

```powershell
gcloud compute scp <本机文件> <用户名>@simpo-l4:AdaptiveSimPO/data/ --zone us-central1-a
```

Windows 上远程路径不要写 `~`，不带目录的文件名就是家目录。

## 5. 安装环境并测显存（云主机）

```bash
bash cloud/setup.sh
```

这个脚本会做以下几件事，大约 5–10 分钟：

1. 用 uv 装 Python 3.14 和 `requirements.txt` 里的版本，环境放在 `.venv/`。
2. 从 Hugging Face 下载 Qwen3-0.6B，并和本机那份的 sha256 对比。
3. 检查数据文件和 CUDA。
4. 跑单元测试。

然后生成 prompt 文件和 on-policy 偏好对：

```bash
.venv/bin/python prepare_data.py
bash cloud/onpolicy.sh
```

`onpolicy.sh` 另建一个环境 `.venv-gen`（Python 3.12 + vLLM），下载 ArmoRM-Llama3-8B-v0.1（约 15 GB），让 Qwen3-0.6B 对每个训练和测试 prompt 各采样 5 个回答（temperature 0.7、top-p 0.8、top-k 20），用 ArmoRM 打分，取最高分和最低分组成一对，写出 `data/uf_onpolicy_train4096.jsonl`（3,832 对）和 `data/uf_onpolicy_test2000.jsonl`（1,860 对）。每个采样的 token log-probability 也存进去，训练时 Z0 的 σ₀ 可以直接用。中断后重跑会跳过已完成的种子。

换了长度设置或机器时，可以先测一步训练的耗时和显存（学习率为 0，不会训练）：

```bash
.venv/bin/python cloud/len_probe.py --mode full --max-length 1024 --max-prompt 512 --widths 448 800 1024
```

每个宽度跑一步，输出耗时和显存峰值，放不下的显示 `OOM`。

## 6. 训练（云主机）

一定要在 tmux 里跑，这样 SSH 断开后训练还会继续：

```bash
tmux new -s simpo
```

```bash
cd ~/AdaptiveSimPO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

`run.sh` 的默认值就是论文的设置：全参数微调、batch 128（micro-batch 16）、学习率 3e-5（10% 预热 + cosine，梯度裁剪 1）、SimPO 的 1024/512 截断，训练 SimPO β=2 γ=1 和 Z0，然后在完整的 AlpacaEval（805 题）和 Arena-Hard（500 题）上生成：

```bash
bash cloud/run.sh --attn flash_attention_2 --shutdown
```

论文里 0.6B 的 SimPO 网格：

```bash
bash cloud/run.sh --lr "1e-5 2e-5 3e-5" --variants "fixed:0.5 fixed:1 fixed:1.5" --alpaca 0 --arena 0
bash cloud/run.sh --beta 5 --variants "fixed:2.5" --alpaca 0 --arena 0
bash cloud/run.sh --beta 10 --variants "fixed:5" --alpaca 0 --arena 0
```

在 L4 上每个模型训练约 45 分钟（30 步），在完整的两个 prompt 集上生成两个模型约 3 小时。

`run.sh` 依次做这些事：

1. 逐个训练变体，已训练完的会跳过，训到一半的从 checkpoint 接着训。
2. 在测试对上打分，写出 `testset_scores.json`（每个模型的准确率和与基线的配对比较）。
3. 取测试集上最好的 fixed 作基线，Z0 也取最好的学习率（事后选，对基线有利）。
4. 这两个模型生成回答。
5. 把 run 目录打包成 `outputs/<run>.tar.gz`（全参数模型的权重不打包）。

换起始模型（例如 Qwen3-4B，要用 A100 40 GB）：`onpolicy/decode.py`、`generate.py` 加 `--model`，训练用 `EXTRA_TRAIN_ARGS="--model models/Qwen3-4B --micro-batch 8"`。

日志在 `outputs/<run>/run.log`，开头一行写着 run 目录名，记下来，续跑时要用。所有参数可以用 `bash cloud/run.sh --help` 查看。

tmux 的基本操作：
- **离开**：按 `Ctrl-b`，再按 `d`。注意在 tmux 里按 `Ctrl-c` 会中断程序。
- **回来**：

```bash
tmux attach -t simpo
```

## 7. 监控与断点续跑（云主机）

```bash
tail -f outputs/run-*/run.log                                 # 实时日志
grep -c . outputs/run-*/zeroparam-sd-inner/metrics.jsonl      # 某个变体已经训练了多少步（共 30 步）
grep "=== .* training" outputs/run-*/run.log                  # 每个变体的开始时间和序号
nvidia-smi                                                    # 显存与 GPU 占用
```

如果虚拟机被停了（比如 Spot 被回收，或者手动停机），在 VM 列表里点 **Start**（Spot 不会自动重启），登录后开 tmux，用**同一个 run 目录和相同的参数**再跑一次：

```bash
bash cloud/run.sh --run-dir outputs/<run> <和原来相同的参数>
```

续跑时：
- 已训练完的变体会跳过。
- 正在训练的那个变体从最近一次 checkpoint 接着训（每 32 步存一次，30 步的训练要用 `--checkpoint-every 16` 才会存），日志里会出现 `resuming from checkpoint at step N`。参数和 checkpoint 不一致时会报错，不会混着训。
- 打分会整个重跑。
- 已经生成完的组会直接复用。

**On VM termination** 一定要是 **Stop**：选 Delete 的话，被回收时磁盘连同 checkpoint 一起删掉。

### 自动续跑和看门狗

不想手动重启的话，可以让虚拟机开机时自己续跑，再让本机定时检查：

1. **启动脚本**（云主机，每次开机以 root 运行，对每个家目录里有 `~/autoresume.sh` 的用户执行它）。在本机安装：

```powershell
gcloud compute instances add-metadata simpo-l4 --zone us-central1-a --metadata-from-file startup-script=cloud/startup-script.sh
```

2. **`~/autoresume.sh` 和 `~/start_full.sh`**（云主机）：把 `cloud/autoresume.example.sh` 复制成 `~/autoresume.sh`，`RUN` 改成你的 run 目录；`~/start_full.sh` 里写正式实验的 `run.sh` 命令，并把第一个参数作为 `--run-dir` 传进去。开机后它会等 GPU 驱动就绪，没有 tmux 会话 `simpo` 就新开一个续跑；结果已经打包（`<run>.tar.gz` 存在）就什么都不做。记录在 `~/autoresume.log`。

3. **看门狗**（本机）：每 5 分钟查一次虚拟机。被回收（Spot preemption）就重新启动；连续 6 次（30 分钟）都因为没货启动不了，就给磁盘做快照，在 `-Zones` 列表里第一个有货的 zone 用快照新建同名虚拟机（带上启动脚本），新机器上确认 tmux 会话起来以后，删掉旧机器和快照。如果虚拟机是正常停下的（`run.sh --shutdown` 跑完，或者你手动点了 Stop），看门狗就退出。

```powershell
Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','cloud\watchdog.ps1'
```

```powershell
Get-Content outputs\watchdog.log -Tail 20
```

看门狗运行时会阻止 Windows 空闲睡眠（退出后恢复），但合上盖子或手动睡眠还是会睡，电脑睡着时它不工作。只查一次、不做任何操作：`cloud\watchdog.ps1 -Once`。停止：在任务管理器里结束对应的 powershell 进程，或者 `Stop-Process -Id (Get-Content outputs\watchdog.pid)`（如果启动时记下了 PID）。

### Spot 起不来时换 zone（本机）

点 Start 时报 “currently unavailable” 说明这个 zone 暂时没有 L4。可以过一会儿再试，也可以用磁盘快照在别的 zone 重建（磁盘里的环境、代码和结果都会带过去）：

```powershell
gcloud compute snapshots create simpo-snap --source-disk <磁盘名> --source-disk-zone <旧 zone>
```

```powershell
gcloud compute instances create simpo-l4 --zone <新 zone> --machine-type g2-standard-8 --accelerator count=1,type=nvidia-l4 --provisioning-model SPOT --instance-termination-action STOP --maintenance-policy TERMINATE --create-disk boot=yes,auto-delete=yes,source-snapshot=simpo-snap,size=100,type=pd-balanced
```

磁盘名用 `gcloud compute disks list` 查。新机器建好、确认数据都在以后，再删掉旧机器和快照：

```powershell
gcloud compute instances delete simpo-l4 --zone <旧 zone>
```

```powershell
gcloud compute snapshots delete simpo-snap
```

## 8. 下载结果（本机）

```powershell
gcloud compute scp <用户名>@simpo-l4:AdaptiveSimPO/outputs/<run>.tar.gz outputs/ --zone us-central1-a
```

```powershell
tar -xzf outputs/<run>.tar.gz -C outputs
```

偏好对的结果已经在 `outputs/<run>/results.md` 和 `testset_scores.json` 里。

模型的 `training_args.json` 里记的是云主机上的路径，全参数模型的权重也不在压缩包里，所以不要在本机对它们重新运行 `score_pairs.py`。打分已经在云上做完了。

## 9. GPT 判定（本机）

基线和 Z0 的名字以 `run.log` 里 `=== test-set accuracy (baseline ...; best fixed: ...; best Z0: ...)` 那一行为准，比如 `fixed-g1` 和 `zeroparam-sd-inner`。以完整的 AlpacaEval 为例：

```powershell
.\.venv\Scripts\python.exe research\llm_judge.py outputs\<run>\generations-ae805-seed42-g16-t0.7-p0.8-k20 --variant zeroparam-sd-inner --baseline <基线名>
```

```powershell
.\.venv\Scripts\python.exe summarize.py outputs\<run>
```

Arena-Hard 同理，把目录换成 `generations-ah500-seed42-g16-t0.7-p0.8-k20`。判定默认用 GPT-6.2-Sol、low reasoning effort，两种回答顺序各判一次。

## 10. 关机与清理（网页控制台）

- **停止计费 GPU**：不用时在 VM 列表里点 **Stop**。停机后 GPU 和 CPU 不再计费，但 100 GB 磁盘照样收费。用了 `--shutdown` 的话，跑完会自动停机。
- **彻底删除**：实验全部做完、结果也下载了以后，点 **Delete** 删掉虚拟机和磁盘。全参数模型的权重只在磁盘上，要保留的话先下载。
- **核对花费**：在 **Billing → Reports** 里看实际花了多少。

---

### 论文的设置

| 项目 | 设置 |
|---|---|
| 模型 | Qwen3-0.6B，全参数微调，bf16 前向和反向，梯度检查点 |
| 优化器 | AdamW，fp32 主权重和 fp32 动量（`--fp32-master cpu` 放在内存里，`gpu` 放在显存里），weight decay 0 |
| 调度 | 学习率 3e-5，前 10% 线性预热，之后 cosine 衰减，梯度范数裁剪 1 |
| 数据 | on-policy 偏好对：训练 3,832 对，测试 1,860 对；batch 128（micro-batch 16），1 epoch = 30 步，seed 42 |
| 长度 | SimPO 的规则：prompt 加较长回答超过 1024 时，prompt 保留最后 512 个 token，仍然超长再把两个回答都截到 512 |
| 损失 | Z0（σ₀ 为起始模型训练对 gap 的标准差，0.6B 为 0.197）；对照 SimPO β=2 γ∈{0.5,1,1.5} × 学习率 {1,2,3}e-5，以及 3e-5 下 β=5 γ=2.5、β=10 γ=5 |
| 评测 | 测试对上的排序准确率；配对 bootstrap 区间和精确 McNemar 检验 |
| 生成 | AlpacaEval 805 题（排除与训练重复的 1 题，实际判 804）、Arena-Hard v0.1 500 题；temperature 0.7、top-p 0.8、top-k 20、最多 2048 个新 token、seed 42、每组 16 题 |
| 判定 | 本机，GPT-6.2-Sol，low reasoning effort，双向判定（第 9 步） |

### 说明

- **全参数微调**是默认设置；`--lora` 改为训练 LoRA adapter（r=16，q/v）。模型权重是 bf16，AdamW 更新的是 fp32 主权重，所以小学习率不会被舍入掉。主权重和 Adam 状态约 7 GB；每个训练好的模型约 1.1 GB，留在云主机上。
- **学习率网格**（`--lr` 给多个值）：每个变体在每个学习率下各训一次，名字带后缀，比如 `fixed-g1-lr1e-05`。只给一个学习率时名字不带后缀。β 不是 2 时，fixed 变体名为 `simpo-b<β>-fixed-g<γ>`。
- **长度**：默认 1024 / 512 / `simpo` 截断；`--truncation always` 把每个 prompt 都截到 `--max-prompt`；`--no-length-limit` 等于总长 8192、prompt 4096，相当于不截断。
- 改了长度设置或训练方式以后，SimPO 基线必须在同一台机器、同样的设置下重训，才能和 Z0 比较。
