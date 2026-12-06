# Training AdaptiveSimPO on Google Cloud

The cloud machine trains the models, scores the preference pairs and generates the answers. GPT judging runs through the Codex desktop app on your own computer, so the generations are downloaded and judged locally. (A Chinese version of this guide is in `cloud/GUIDE.zh.md`.)

The steps take place in three places:

- **Local machine**: PowerShell, in the repository root.
- **VM**: a Linux terminal reached over SSH.
- **Web console**: <https://console.cloud.google.com>.

The example uses one NVIDIA L4 (24 GB). Menu names in the console may differ slightly from those below. Replace `us-central1-a` in the commands with the zone your VM is in.

---

## 1. Account and credits (web console)

1. **Check the account type.** Free Trial accounts cannot attach GPUs. On the **Billing** page click **Activate full account**; the remaining trial credit stays available. If your credit comes from a course or education coupon, link the project to the billing account that holds it.
2. **Create a project**, for example `simpo`, and check that it is linked to the billing account with the credit.
3. **Set budget alerts.** Under **Billing → Budgets & alerts**, set an amount, for example at 50% and 90% of the credit, to get an e-mail when spending reaches it. Alerts do not stop spending.
4. **Enable the Compute Engine API.** The console offers to enable it the first time you open **Compute Engine**.

## 2. Request GPU quota (web console)

New projects usually have a GPU quota of 0, and a VM with a GPU cannot be created until it is raised.

1. Open **IAM & Admin → Quotas & System Limits**.
2. Search for `GPUs (all regions)` and request a limit of **1**.
3. Search for `NVIDIA L4 GPUs` and request **1** in the region you will use; for Spot VMs also request `Preemptible NVIDIA L4 GPUs`. Quotas are per region, so check a region's quota before moving to it.
4. Approval can take minutes or a day or two; you are notified by e-mail.

## 3. Create the VM (web console)

**Compute Engine → VM instances → Create instance**:

| Setting | Choice |
|---|---|
| Name | `simpo-l4` |
| Region / Zone | A zone with L4 GPUs, for example in `us-central1`, `us-east1`, `us-east4`, `us-west1` or `us-west4`; on `ZONE_RESOURCE_POOL_EXHAUSTED` or "currently unavailable", try another zone |
| Machine configuration | **GPUs** → GPU type **NVIDIA L4**, 1 GPU; machine type **g2-standard-8** (8 vCPUs, 32 GB memory) |
| Boot disk | **Change** → Operating system **Deep Learning on Linux** → the image with the newest CUDA; size **100 GB** |
| VM provisioning model | **Spot** (about two-thirds cheaper, but can be reclaimed at any time) with **On VM termination: Stop**, or **Standard** |

Leave the rest at the defaults and click **Create**.

GPU drivers:
- **Deep Learning image**: the first SSH login asks whether to install the NVIDIA driver; answer `y` and wait a few minutes. When `nvidia-smi` lists the L4, the driver is installed.
- **Plain Ubuntu image**: install the driver yourself, following Google's "Install GPU drivers" documentation.

`nvidia-smi` shows the `CUDA Version` in its top-right corner:
- **13.0 or higher**: the default PyTorch build (cu130) works.
- **Below 13.0**: in step 5 use the matching PyTorch index, for example `TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash cloud/setup.sh`. pytorch.org lists the available builds.

## 4. Code and data

### Connecting (either way)

- **SSH in the browser**: click **SSH** in the VM list. The window's top-right menu has **Upload file / Download file**.
- **Google Cloud CLI on your computer**: install it from <https://cloud.google.com/sdk/docs/install>, run `gcloud init` to sign in and choose the project, then log in with:

```powershell
gcloud compute ssh <user>@simpo-l4 --zone us-central1-a
```

`<user>` is the Linux user of the browser SSH session, whose home directory holds the code. Without it, gcloud logs in as your local Windows user name and does not see that copy.

### Get the code (VM)

```bash
git clone https://github.com/benzeng03/AdaptiveSimPO.git
cd AdaptiveSimPO
```

Later updates: run `git pull` in `~/AdaptiveSimPO`.

### Data (VM)

The data files are not in git. Put the two official UltraFeedback-binarized Parquet files (`train_prefs` and `test_prefs` of [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)) in `data/ultrafeedback_binarized/`. After the environment is installed (step 5), `prepare_data.py` writes the training prompt file `data/uf_train4096.jsonl` and the test prompt file `data/uf_test2000.jsonl`. To generate on Arena-Hard, also put `question.jsonl` (v0.1, from `lm-sys/arena-hard-auto`) in `data/arena-hard-v0.1/`.

Uploading from your computer:

```powershell
gcloud compute scp <local file> <user>@simpo-l4:AdaptiveSimPO/data/ --zone us-central1-a
```

On Windows, do not write `~` in the remote path; a bare file name means the home directory.

## 5. Environment, data and a memory check (VM)

```bash
bash cloud/setup.sh
```

The script takes about 5–10 minutes:

1. Installs Python 3.14 and the versions in `requirements.txt` with uv, in `.venv/`.
2. Downloads Qwen3-0.6B from Hugging Face and checks its sha256 against the reference copy.
3. Checks the data files and CUDA.
4. Runs the unit tests.

Then build the prompt files and the on-policy preference pairs:

```bash
.venv/bin/python prepare_data.py
bash cloud/onpolicy.sh
```

`onpolicy.sh` creates a second environment, `.venv-gen` (Python 3.12 with vLLM), downloads ArmoRM-Llama3-8B-v0.1 (about 15 GB), lets Qwen3-0.6B sample five answers to every training and test prompt (temperature 0.7, top-p 0.8, top-k 20), scores them with ArmoRM and pairs the highest-scoring answer with the lowest-scoring one. It writes `data/uf_onpolicy_train4096.jsonl` (3,832 pairs) and `data/uf_onpolicy_test2000.jsonl` (1,860 pairs). The log-probability of every sampled token is stored as well, so Z0's $\sigma_0$ can be taken from it during training. A rerun after an interruption skips the finished seeds.

After changing the lengths or the machine, you can time one training step and measure its memory first (learning rate 0, nothing is trained):

```bash
.venv/bin/python cloud/len_probe.py --mode full --max-length 1024 --max-prompt 512 --widths 448 800 1024
```

Each width runs one step and prints the time and the peak memory, or `OOM` if it does not fit.

## 6. Training (VM)

Always run inside tmux, so that training continues when SSH disconnects:

```bash
tmux new -s simpo
```

```bash
cd ~/AdaptiveSimPO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

The defaults of `run.sh` are the reported setup: full fine-tuning, batches of 128 pairs (micro-batches of 16), learning rate 3e-5 (10% warm-up, cosine decay, gradient-norm clipping at 1) and SimPO's 1024/512 truncation. It trains SimPO with β=2, γ=1 and Z0, then generates on the full AlpacaEval (805 prompts) and Arena-Hard (500 prompts) sets:

```bash
bash cloud/run.sh --attn flash_attention_2 --shutdown
```

The SimPO grid of the 0.6B comparison:

```bash
bash cloud/run.sh --lr "1e-5 2e-5 3e-5" --variants "fixed:0.5 fixed:1 fixed:1.5" --alpaca 0 --arena 0
bash cloud/run.sh --beta 5 --variants "fixed:2.5" --alpaca 0 --arena 0
bash cloud/run.sh --beta 10 --variants "fixed:5" --alpaca 0 --arena 0
```

On an L4, training one model takes about 45 minutes (30 updates), and generating with two models on both full prompt sets about 3 hours.

`run.sh` does the following, in order:

1. Trains the variants one by one; finished ones are skipped, and an interrupted one resumes from its checkpoint.
2. Scores them on the test pairs and writes `testset_scores.json` (each model's accuracy and its paired comparison with the baseline).
3. Takes the fixed variant with the highest test accuracy as the baseline, and the Z0 model with the best learning rate (selected after the fact, which favors the baseline).
4. Generates answers with these two models.
5. Packs the run directory as `outputs/<run>.tar.gz` (without the full-model weights).

For another starting model (for example Qwen3-4B, which needs an A100 40 GB): pass `--model` to `onpolicy/decode.py` and `generate.py`, and train with `EXTRA_TRAIN_ARGS="--model models/Qwen3-4B --micro-batch 8"`.

The log is `outputs/<run>/run.log`; its first line names the run directory, which a resumed run needs. `bash cloud/run.sh --help` lists every option.

tmux basics:
- **Detach**: press `Ctrl-b`, then `d`. `Ctrl-c` inside tmux stops the program.
- **Reattach**:

```bash
tmux attach -t simpo
```

## 7. Monitoring and resuming (VM)

```bash
tail -f outputs/run-*/run.log                                 # live log
grep -c . outputs/run-*/zeroparam-sd-inner/metrics.jsonl      # steps a variant has trained (30 in all)
grep "=== .* training" outputs/run-*/run.log                  # start time and index of each variant
nvidia-smi                                                    # GPU memory and load
```

If the VM stops (a Spot VM is reclaimed, or you stop it), click **Start** in the VM list (Spot VMs do not restart on their own), log in, open tmux and run again with **the same run directory and the same options**:

```bash
bash cloud/run.sh --run-dir outputs/<run> <the same options as before>
```

On a rerun:
- Finished variants are skipped.
- The variant in training resumes from its latest checkpoint (one every 32 steps; a 30-step run needs `--checkpoint-every 16` to write one), and the log shows `resuming from checkpoint at step N`. Options that differ from the checkpoint's are refused, so runs are never mixed.
- Scoring runs again in full.
- Finished generation groups are reused.

**On VM termination** must be **Stop**: with Delete, a reclaimed VM loses its disk, checkpoints included.

### Automatic resumption and the watchdog

To avoid restarting by hand, let the VM resume on boot and let your computer check on it:

1. **Startup script** (VM; runs as root at every boot and executes `~/autoresume.sh` for each user who has one). Install it from your computer:

```powershell
gcloud compute instances add-metadata simpo-l4 --zone us-central1-a --metadata-from-file startup-script=cloud/startup-script.sh
```

2. **`~/autoresume.sh` and `~/start_full.sh`** (VM): copy `cloud/autoresume.example.sh` to `~/autoresume.sh` and set `RUN` to your run directory; put the `run.sh` command of the experiment in `~/start_full.sh`, passing its first argument as `--run-dir`. On boot the script waits for the GPU driver and, if there is no tmux session `simpo`, opens one that resumes the run; once the results are packed (`<run>.tar.gz` exists) it does nothing. It logs to `~/autoresume.log`.

3. **Watchdog** (your computer): checks the VM every 5 minutes. A reclaimed (preempted) VM is started again. If it cannot start six times in a row (30 minutes) because the zone has no capacity, it snapshots the disk, recreates the VM under the same name from the snapshot in the first zone of `-Zones` with capacity (with the startup script), and after confirming that the tmux session is up on the new VM deletes the old VM and the snapshot. If the VM stopped normally (`run.sh --shutdown` finished, or you clicked Stop), the watchdog exits.

```powershell
Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','cloud\watchdog.ps1'
```

```powershell
Get-Content outputs\watchdog.log -Tail 20
```

While it runs, the watchdog keeps Windows from sleeping when idle (restored when it exits), but closing the lid or putting the computer to sleep still stops it. To check once without acting: `cloud\watchdog.ps1 -Once`. To stop it, end its powershell process in Task Manager, or run `Stop-Process -Id (Get-Content outputs\watchdog.pid)` if its PID was recorded.

### Moving to another zone when Spot capacity runs out (your computer)

"currently unavailable" on Start means the zone has no L4 free at the moment. Try again later, or rebuild the VM in another zone from a disk snapshot (the environment, code and results come along):

```powershell
gcloud compute snapshots create simpo-snap --source-disk <disk name> --source-disk-zone <old zone>
```

```powershell
gcloud compute instances create simpo-l4 --zone <new zone> --machine-type g2-standard-8 --accelerator count=1,type=nvidia-l4 --provisioning-model SPOT --instance-termination-action STOP --maintenance-policy TERMINATE --create-disk boot=yes,auto-delete=yes,source-snapshot=simpo-snap,size=100,type=pd-balanced
```

`gcloud compute disks list` shows the disk name. Once the new VM is up and the data is there, delete the old VM and the snapshot:

```powershell
gcloud compute instances delete simpo-l4 --zone <old zone>
```

```powershell
gcloud compute snapshots delete simpo-snap
```

## 8. Downloading the results (your computer)

```powershell
gcloud compute scp <user>@simpo-l4:AdaptiveSimPO/outputs/<run>.tar.gz outputs/ --zone us-central1-a
```

```powershell
tar -xzf outputs/<run>.tar.gz -C outputs
```

The pair results are already in `outputs/<run>/results.md` and `testset_scores.json`.

The models' `training_args.json` hold paths on the VM, and the full-model weights are not in the archive, so do not rerun `score_pairs.py` on them locally; scoring was done on the VM.

## 9. GPT judging (your computer)

Take the baseline and Z0 names from the `=== test-set accuracy (baseline ...; best fixed: ...; best Z0: ...)` line of `run.log`, for example `fixed-g1` and `zeroparam-sd-inner`. For the full AlpacaEval set:

```powershell
.\.venv\Scripts\python.exe research\llm_judge.py outputs\<run>\generations-ae805-seed42-g16-t0.7-p0.8-k20 --variant zeroparam-sd-inner --baseline <baseline>
```

```powershell
.\.venv\Scripts\python.exe summarize.py outputs\<run>
```

For Arena-Hard, use the directory `generations-ah500-seed42-g16-t0.7-p0.8-k20`. The judge is GPT-6.2-Sol with low reasoning effort by default, called once for each answer order.

## 10. Stopping and cleaning up (web console)

- **Stop paying for the GPU**: click **Stop** in the VM list when it is not in use. A stopped VM is not billed for GPU and CPU, but the 100 GB disk still is. With `--shutdown`, the VM stops itself when the run finishes.
- **Delete everything**: when all experiments are done and the results downloaded, **Delete** the VM and its disk. Full-model weights exist only on the disk; download any you want to keep first.
- **Check the cost**: **Billing → Reports** shows what was spent.

---

### The reported setup

| Item | Setting |
|---|---|
| Model | Qwen3-0.6B, full fine-tuning, bf16 forward and backward passes, gradient checkpointing |
| Optimizer | AdamW on fp32 master weights and fp32 moments (`--fp32-master cpu` keeps them in CPU memory, `gpu` on the GPU), weight decay 0 |
| Schedule | Learning rate 3e-5, linear warm-up over the first 10%, then cosine decay, gradient-norm clipping at 1 |
| Data | On-policy preference pairs: 3,832 training and 1,860 test pairs; batches of 128 (micro-batches of 16), one epoch = 30 updates, seed 42 |
| Lengths | SimPO's rule: if the prompt plus the longer answer exceeds 1,024 tokens, keep the last 512 prompt tokens; if still too long, cut both answers to 512 |
| Losses | Z0 ($\sigma_0$ is the standard deviation of the starting model's gaps on the training pairs: 0.197 for 0.6B); against SimPO with β=2, γ ∈ {0.5, 1, 1.5} × learning rates {1, 2, 3}e-5, and β=5, γ=2.5 and β=10, γ=5 at 3e-5 |
| Evaluation | Ranking accuracy on the test pairs; paired bootstrap intervals and exact McNemar tests |
| Generation | 805 AlpacaEval prompts (one also appears in training and is excluded, leaving 804 for judging) and the 500 Arena-Hard v0.1 prompts; temperature 0.7, top-p 0.8, top-k 20, at most 2,048 new tokens, seed 42, 16 prompts per group |
| Judging | Local, GPT-6.2-Sol with low reasoning effort, both answer orders (step 9) |

### Notes

- **Full fine-tuning** is the default; `--lora` trains LoRA adapters (r=16, q/v) instead. The model weights are bf16, but AdamW updates fp32 master weights, so small learning rates are not rounded away. The masters and Adam state take about 7 GB; each trained model takes about 1.1 GB and stays on the VM.
- **Learning-rate grid** (several values in `--lr`): every variant is trained at each learning rate and named with a suffix, for example `fixed-g1-lr1e-05`. With one learning rate the name has no suffix. When β is not 2, a fixed variant is named `simpo-b<β>-fixed-g<γ>`.
- **Lengths**: the default is 1024 / 512 with `simpo` truncation; `--truncation always` cuts every prompt to `--max-prompt`; `--no-length-limit` sets 8192 / 4096, which cuts nothing.
- After changing the lengths or the training setup, retrain the SimPO baseline on the same machine with the same settings before comparing it with Z0.
