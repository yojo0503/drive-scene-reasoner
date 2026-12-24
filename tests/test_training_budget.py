import importlib.util
from pathlib import Path
from types import SimpleNamespace

script = Path(__file__).parents[1] / "scripts/budgeted_worker.py"
spec = importlib.util.spec_from_file_location("budgeted_worker", script)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def state(step=7):
    return SimpleNamespace(global_step=step, max_steps=100, epoch=0.4, is_world_process_zero=True)


def control():
    return SimpleNamespace(should_training_stop=False, should_save=False, should_evaluate=True)


def test_deadline_saves_once_and_suppresses_epoch_validation(tmp_path):
    callback = worker.make_callback(object, tmp_path, 100, lambda flag: flag, now=lambda: 101)
    args = SimpleNamespace(output_dir=str(tmp_path / "checkpoints"))
    flags = control()
    callback.on_step_end(args, state(), flags)
    assert flags.should_training_stop and flags.should_save and not flags.should_evaluate
    callback.on_save(args, state(), flags)
    flags.should_evaluate = True
    callback.on_epoch_end(args, state(), flags)
    assert flags.should_training_stop and not flags.should_evaluate and not flags.should_save
    assert (tmp_path / "latest_checkpoint.json").is_file()


def test_stop_request_on_another_rank_stops_this_rank(tmp_path):
    callback = worker.make_callback(object, tmp_path, 100, lambda local_flag: True, now=lambda: 1)
    flags = control()
    callback.on_step_end(SimpleNamespace(), state(), flags)
    assert flags.should_training_stop and flags.should_save and not flags.should_evaluate


def test_manual_stop_and_resume_keep_original_target(tmp_path):
    callback = worker.make_callback(object, tmp_path, 100, lambda flag: flag, now=lambda: 1)
    flags = control()
    callback.on_step_end(SimpleNamespace(), state(21), flags)
    assert not flags.should_training_stop
    (tmp_path / "STOP_REQUESTED").touch()
    callback.on_step_end(SimpleNamespace(), state(22), flags)
    assert flags.should_training_stop and flags.should_save
    callback.on_train_end(SimpleNamespace(), state(22), flags)
    import json
    outcome = json.loads((tmp_path / "training_outcome.json").read_text())
    assert outcome["status"] == "paused_at_budget"
    assert outcome["global_step"] == 22 and outcome["max_steps"] == 100


def test_near_deadline_skips_long_validation_but_continues_training(tmp_path):
    callback = worker.make_callback(object, tmp_path, 100, lambda flag: flag, now=lambda: 90, minimum_eval_seconds=20)
    flags = control()
    callback.on_epoch_end(SimpleNamespace(), state(), flags)
    assert not flags.should_evaluate
    assert not flags.should_training_stop
    assert not flags.should_save


def test_budgeted_command_keeps_target_and_switches_ddp_validation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    plan_spec = importlib.util.spec_from_file_location("train_budgeted", Path(__file__).parents[1] / "scripts/train_budgeted.py")
    training = importlib.util.module_from_spec(plan_spec)
    plan_spec.loader.exec_module(training)
    monkeypatch.setattr(training, "build_plan", lambda args: {
        "command": ["swift", "sft", "--num_train_epochs", "2", "--deepspeed", "zero3", "--eval_steps", "50"],
        "environment": {}, "code_dirty": False})
    args = SimpleNamespace(budget_hours=72, gpus=[2, 3], output_dir=str(tmp_path))
    plan = training.build_budgeted_plan(args)
    cmd = plan["command"]
    assert "--deepspeed" not in cmd and "--eval_steps" not in cmd
    assert cmd[cmd.index("--num_train_epochs") + 1] == "2"
    assert cmd[cmd.index("--eval_strategy") + 1] == "epoch"
    assert cmd[cmd.index("--save_steps") + 1] == "250"
    assert cmd[cmd.index("--use_logits_to_keep") + 1] == "true"
    assert plan["environment"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert plan["max_duration_seconds"] == 72 * 3600
