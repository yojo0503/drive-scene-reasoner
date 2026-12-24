"""在参数更新结束时保存并暂停，确保限时训练可以完整续训。"""
import json
import os
from pathlib import Path
import time


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def make_callback(base_class, run_dir, deadline, sync_stop, now=time.time, minimum_eval_seconds=10800):
    """同步停止决定，避免某张卡退出后其他卡仍等待梯度通信。"""
    class BudgetCallback(base_class):
        def __init__(self):
            self.stop_requested = False
            self.last_saved_step = -1
            self.started = now()

        def check_stop(self):
            local_stop = now() >= deadline or (run_dir / "STOP_REQUESTED").exists()
            self.stop_requested = sync_stop(self.stop_requested or local_stop)
            return self.stop_requested

        def apply_stop(self, state, control):
            if self.check_stop():
                control.should_training_stop = True
                control.should_evaluate = False
                control.should_save = self.last_saved_step != state.global_step

        def on_step_end(self, args, state, control, **kwargs):
            self.apply_stop(state, control)
            if state.is_world_process_zero:
                write_json(run_dir / "progress.json", {
                    "global_step": state.global_step, "max_steps": state.max_steps,
                    "epoch": state.epoch, "updated_unix": now(), "deadline_unix": deadline,
                    "budget_stop_requested": self.stop_requested,
                    "last_saved_step": self.last_saved_step})

        def on_epoch_end(self, args, state, control, **kwargs):
            # Trainer 在提前停止后也会调用此事件，避免又触发一次完整验证。
            self.apply_stop(state, control)
            skip_validation = sync_stop(now() + minimum_eval_seconds >= deadline)
            if skip_validation:
                control.should_evaluate = False
                if state.is_world_process_zero:
                    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"event": "validation_skipped_near_deadline", "step": state.global_step}) + "\n")

        def on_save(self, args, state, control, **kwargs):
            self.last_saved_step = state.global_step
            if state.is_world_process_zero:
                write_json(run_dir / "latest_checkpoint.json", {
                    "global_step": state.global_step,
                    "path": str(Path(args.output_dir) / f"checkpoint-{state.global_step}"),
                    "saved_unix": now()})

        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs:
                # 状态文件只保存数值，不复制原始驾驶问答。
                numeric = {key: val for key, val in logs.items() if isinstance(val, (int, float, bool))}
                with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"step": state.global_step, **numeric}) + "\n")

        def on_train_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                write_json(run_dir / "training_outcome.json", {
                    "status": "paused_at_budget" if self.stop_requested else "training_complete",
                    "global_step": state.global_step, "max_steps": state.max_steps,
                    "epoch": state.epoch, "ended_unix": now(), "deadline_unix": deadline})

    return BudgetCallback()


def main():
    import torch
    import torch.distributed as distributed
    from transformers import TrainerCallback
    from swift.trainers import Seq2SeqTrainer
    from swift.pipelines import sft_main

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("DRS_MEMORY_FRACTION", "0.9")), rank)
    torch.set_num_threads(2)
    run_dir = Path(os.environ["DRS_RUN_DIR"])
    deadline = float(os.environ["DRS_DEADLINE_UNIX"])
    minimum_eval_seconds = float(os.environ.get("DRS_MIN_EVAL_REMAINING_SECONDS", "10800"))

    def sync_stop(value):
        flag = torch.tensor(int(value), device=rank, dtype=torch.int32)
        if distributed.is_initialized():
            distributed.all_reduce(flag, op=distributed.ReduceOp.MAX)
        return bool(flag.item())

    callback = make_callback(TrainerCallback, run_dir, deadline, sync_stop, minimum_eval_seconds=minimum_eval_seconds)
    original_init = Seq2SeqTrainer.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.add_callback(callback)

    Seq2SeqTrainer.__init__ = initialize
    sft_main()


if __name__ == "__main__":
    main()
