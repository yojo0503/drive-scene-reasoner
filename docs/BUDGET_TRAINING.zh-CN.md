# 限时 DDP LoRA 训练

这个入口适合先训练一段时间、之后再续训。它保留两轮训练目标和完整数据，在本次预算结束时保存模型、优化器、调度器和训练位置，之后从检查点继续。

## 文件与运行方式

- `scripts/train_budgeted.py`：复用原数据校验，生成 DDP 命令、记录环境并管理进程。
- `scripts/budgeted_worker.py`：同步所有显卡的停止决定，在参数更新结束后保存并暂停。
- `tests/test_training_budget.py`：验证预算停止、跨卡停止、避免重复保存和跳过临近截止时间的完整验证。

在项目根目录，使用已安装 GPU 依赖的 Python 环境。先检查计划：

```bash
python scripts/train_budgeted.py \
  --model "$MODEL_DIR" \
  --dataset "$DATA_DIR/train_swift.jsonl" \
  --val-dataset "$DATA_DIR/val_swift.jsonl" \
  --gpus 2 3 --budget-hours 72 \
  --output-dir outputs/ddp-72h-run
```

其中 `MODEL_DIR` 为本地 Qwen3-VL 模型目录，`DATA_DIR` 为 `drivescene prepare` 生成的数据目录。GPU 编号是示例，应选择显存和计算余量充足的卡。

确认计划后，在 tmux 内给相同命令增加 `--execute` 才会启动。默认每卡 batch=1、梯度累积 8、每图 64～128 个视觉 token、最大序列长度 4096；冻结视觉模块，采用 BF16、SDPA、LoRA rank=16/alpha=32、DDP 和答案位置优化。每 250 次更新保存一次，保留最近三个检查点；完整验证在每轮结束时执行。

预算从训练启动器通过数据检查后开始计时，包括模型加载、训练、验证和存盘。到达预算时，在下一次安全的参数更新结束后保存退出；剩余不足三小时时不启动新的完整验证。正常停止可能有一次参数更新和存盘的时间偏差。若进程异常挂起，预算后额外 30 分钟仍未结束，启动器将终止本次进程组，最后一个完整的定期检查点可用于恢复。

## 查看与停止

运行目录包含 `run_plan.json`、`pip-freeze.txt`、`process.json`、`progress.json`、`metrics.jsonl`、`training.log` 及 `checkpoints/`。`latest_checkpoint.json` 记录最近保存位置；`exit_status.json` 记录最终状态和完整检查点路径。

如需提前暂停，创建运行目录下的 `STOP_REQUESTED` 空文件。回调会在更新结束时保存；不要直接删除进程或检查点文件。

## 后续续训

使用新的运行目录，增加 `--resume-from-checkpoint`，指定旧运行的完整 `checkpoint-步数` 目录，其余模型、数据、卡数和训练参数保持一致。例如：

```bash
python scripts/train_budgeted.py \
  --model "$MODEL_DIR" \
  --dataset "$DATA_DIR/train_swift.jsonl" \
  --val-dataset "$DATA_DIR/val_swift.jsonl" \
  --gpus 2 3 --budget-hours 72 \
  --resume-from-checkpoint outputs/ddp-72h-run/checkpoints/checkpoint-1000 \
  --output-dir outputs/ddp-continuation --execute
```

它继续原来的两轮目标，不会额外增加两轮。预算耗尽属于暂停，不代表模型已训练完成。训练日志中的 loss 用于观察学习过程，正式问答效果需要后续独立评测。GPU 资源变化、磁盘繁忙和更长输入可能影响速度与显存；输出、数据、模型及日志不提交到 Git。

CPU 验证可运行 `pytest -q tests/test_training_budget.py tests/test_training_plan.py`。首次使用新运行环境时，应以独立小数据目录做短跑，确认 `training_outcome.json` 为 `paused_at_budget`，检查点含优化器和调度器，之后再使用完整数据。
