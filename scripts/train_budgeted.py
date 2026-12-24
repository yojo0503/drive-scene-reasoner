"""检查、记录并启动有时间预算的 DDP LoRA 训练，默认只打印计划。"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from training_plan import build_plan
from budgeted_worker import write_json


def set_option(command, flag, value):
    if flag in command:
        position = command.index(flag)
        command[position + 1] = str(value)
    else:
        command.extend([flag, str(value)])


def remove_option(command, flag):
    if flag in command:
        position = command.index(flag)
        del command[position:position + 2]


def build_budgeted_plan(args):
    if not 0 < args.budget_hours <= 72:
        raise ValueError("单次训练预算必须大于 0 且不超过 72 小时")
    if len(set(args.gpus)) != len(args.gpus) or not args.gpus:
        raise ValueError("请明确选择不重复的 GPU 编号")
    args.gpu_count = len(args.gpus)
    plan = build_plan(args)
    sft = list(plan["command"][2:])
    remove_option(sft, "--deepspeed")
    remove_option(sft, "--eval_steps")
    for flag, value in [
        ("--eval_strategy", "epoch"), ("--save_strategy", "steps"),
        ("--save_steps", "250"), ("--save_total_limit", "3"),
        ("--use_logits_to_keep", "true"), ("--ddp_find_unused_parameters", "false"),
        ("--dataloader_num_workers", "2"), ("--dataset_num_proc", "1"),
        ("--report_to", "none"),
        ("--output_dir", str(Path(args.output_dir).resolve() / "checkpoints")),
    ]:
        set_option(sft, flag, value)
    # 保留原两轮目标和学习率调度；时间到时暂停，而不是把训练目标缩短为三天。
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               "--nproc_per_node", str(args.gpu_count), str(Path(__file__).with_name("budgeted_worker.py")), *sft]
    plan.update(command=command, budget_hours=args.budget_hours, physical_gpus=args.gpus,
                backend="ddp", max_duration_seconds=args.budget_hours * 3600,
                validation="每轮一次；剩余不足三小时时跳过", checkpoint_interval_steps=250)
    plan["environment"].update({"CUDA_VISIBLE_DEVICES": ",".join(map(str, args.gpus)),
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "DRS_RUN_DIR": str(Path(args.output_dir).resolve()), "DRS_MEMORY_FRACTION": "0.9"})
    return plan


def latest_complete_checkpoint(output):
    candidates = []
    for path in (output / "checkpoints").glob("checkpoint-*"):
        required = ["trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors"]
        if all((path / name).is_file() for name in required):
            state = json.loads((path / "trainer_state.json").read_text())
            candidates.append((state["global_step"], path))
    return str(max(candidates, default=(0, ""))[1]) or None


def main():
    config = json.loads((Path(__file__).parents[1] / "configs/lora_qwen3vl8b.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=config["model"])
    parser.add_argument("--dataset", default=config["dataset"])
    parser.add_argument("--val-dataset", default=config["val_dataset"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--budget-hours", type=float, default=72)
    parser.add_argument("--min-image-tokens", type=int, default=config["min_image_tokens"])
    parser.add_argument("--max-image-tokens", type=int, default=config["max_image_tokens"])
    parser.add_argument("--max-length", type=int, default=config["max_length"])
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = build_budgeted_plan(args)
    print(shlex.join(plan["command"]), flush=True)
    if not args.execute:
        print("仅检查计划，未加载模型或启动训练。", flush=True)
        return
    if plan["code_dirty"] or not os.environ.get("TMUX"):
        raise ValueError("实际训练需要干净的代码提交和 tmux 会话")
    if importlib.metadata.version("ms-swift") != "4.6.0":
        raise ValueError("本入口使用已验证的 ms-swift 4.6.0")
    state = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    devices = {int(cells[0]): (int(cells[1]), int(cells[2])) for line in state.splitlines() if (cells := line.split(","))}
    if any(g not in devices or devices[g][0] < 22500 or devices[g][1] > 40 for g in args.gpus):
        raise ValueError("所选 GPU 当前显存余量或计算余量不足，请重新选择")
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("本次运行目录已存在；续训请使用新的运行目录及 --resume-from-checkpoint")
    output.mkdir(parents=True)
    started = time.time()
    deadline = started + plan["max_duration_seconds"]
    plan.update(status="launch_requested", started_unix=started, deadline_unix=deadline, gpu_state_before=devices)
    plan["environment"]["DRS_DEADLINE_UNIX"] = str(deadline)
    write_json(output / "run_plan.json", plan)
    (output / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))

    def request_stop(signum, frame):
        (output / "STOP_REQUESTED").touch()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with (output / "training.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(plan["command"], env={**os.environ, **plan["environment"]},
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(output / "process.json", {"launcher_pid": os.getpid(), "torchrun_pid": process.pid,
                                            "started_unix": started, "deadline_unix": deadline})
        hard_stop = False
        while process.poll() is None:
            if time.time() >= deadline:
                (output / "STOP_REQUESTED").touch()
            # 回调负责正常保存退出；额外宽限用于存盘，防止异常通信无限挂起。
            if time.time() >= deadline + 1800:
                os.killpg(process.pid, signal.SIGTERM)
                hard_stop = True
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                break
            time.sleep(15)
        code = process.wait()
    outcome_path = output / "training_outcome.json"
    outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else {}
    write_json(output / "exit_status.json", {"returncode": code, "ended_unix": time.time(),
        "hard_stop": hard_stop, "outcome": outcome,
        "latest_complete_checkpoint": latest_complete_checkpoint(output) or args.resume_from_checkpoint})
    print("本次运行已结束，状态和可续训检查点记录在 exit_status.json。", flush=True)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
