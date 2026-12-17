# 驾驶场景案例库与看图对照

案例页可以点开每个相机的原图，同时查看标准答案、原始模型回答和微调后回答。页面从已生成的结果中读数据。点击「看图对照」可以查看不同相机输入条件下的正确率。

## 准备案例目录

运行下面命令前，请先准备验证清单与一次完整的原始模型和微调模型对比。对比目录内需有 `plan.json`、`comparison.json`、`base/predictions.jsonl`、`lora/predictions.jsonl`。各预测文件每行是一个包含 `id` 和 `prediction` 的 JSON 对象。

```bash
python -m pip install -e '.[api]'

export VAL_MANIFEST=/path/to/prepared/val_manifest.jsonl
export ANSWER_RUN=/path/to/finished-answer-comparison
export IMAGE_ROOT=/path/to/extracted/nuscenes
export BROWSER_DIR="$PWD/outputs/case-browser"
export VISION_DIR="$PWD/outputs/vision-ablation"
export CASE_SOCKET="$HOME/.local/run/drive-scene-browser/browser.sock"

python -m drivescene.case_browser prepare \
  --manifest "$VAL_MANIFEST" --run "$ANSWER_RUN" \
  --output "$BROWSER_DIR/catalog.json"
```

案例按感知、预测、规划、自车行为各选五条，尽量兼顾微调后匹配、微调后失配、两者均匹配、两者均失配。网页顶栏的全量指标来自原始对比报告，20 个展示案例只供浏览。

## 加入逐题对比和关键物体框

完成下文的看图对照实验后，使用同一批题对和两版预测生成逐题清单。将 `FRAME_GRAPHS` 指向数据准备生成的 `frame_graphs.jsonl`。没有标注时可省略 `--graphs`。

```bash
export FRAME_GRAPHS="$(dirname "$VAL_MANIFEST")/frame_graphs.jsonl"
python -m drivescene.case_browser changes \
  --run "$VISION_DIR" --graphs "$FRAME_GRAPHS" \
  --output "$BROWSER_DIR/pair_changes.jsonl"
```

在下方启动命令中加上 `--changes "$BROWSER_DIR/pair_changes.jsonl"`，进入「逐题对比」。默认先看微调退步的题目，可以按方向和结果筛选、切换上下题，或点「同题另一场景」查看相同问题在相反标签下的回答。开启「显示 DriveLM 标注框」后，缩略图与放大图均会标出数据集提供的关键物体。框只覆盖部分物体，编号限当前帧使用。

这里仅统计正确六视角下的 Yes/No 判断，每道题按样本编号对齐。两题全对要求同一对的两道题都答对。无法解析的回答单列，缺失或重复编号会中止导出并报告编号。运行 `python -m pytest -q tests/test_pair_changes.py` 可用小样例检查对齐和评分。

## 启动并访问页面

在服务器的 tmux 会话中运行：

```bash
python -m drivescene.case_browser serve \
  --catalog "$BROWSER_DIR/catalog.json" --image-root "$IMAGE_ROOT" \
  --socket "$CASE_SOCKET" --ablation "$VISION_DIR/comparison.json"
```

在本地终端建立 SSH 隧道，将示例中的服务器和套接字换成实际值：

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8786:/remote/home/.local/run/drive-scene-browser/browser.sock user@server
```

保持终端打开，浏览器访问 `http://127.0.0.1:8786`。页面基于受限数据，套接字目录权限设为 `700`，页面只从指定图片根目录读取已选案例的图片。若要换本地端口，只修改命令中第一处 `8786` 和浏览器地址。

## 复跑看图对照

`prepare` 使用数据准备阶段保存的哈希与场景划分，默认以种子 42 在六个方向上各抽八对感知存在题。同一对的题目和相机顺序完全相同，来自不同场景，标准答案一正一反。每个方向选用不同的题目模板，并尽量覆盖更多场景。

```bash
python -m drivescene.vision_ablation prepare \
  --manifest "$VAL_MANIFEST" --output "$VISION_DIR/pairs.json"

# 在空闲显卡上运行以下两条命令，也可以用两张卡在两个 tmux 窗口分别运行。
export CUDA_VISIBLE_DEVICES=0
export MODEL_DIR=/path/to/Qwen3-VL-8B-Instruct
export ADAPTER_DIR=/path/to/LoRA-checkpoint

python -m drivescene.vision_ablation infer --pairs "$VISION_DIR/pairs.json" \
  --output "$VISION_DIR/base" --variant base --model "$MODEL_DIR"

python -m drivescene.vision_ablation infer --pairs "$VISION_DIR/pairs.json" \
  --output "$VISION_DIR/lora" --variant lora --model "$MODEL_DIR" --adapter "$ADAPTER_DIR"

python -m drivescene.vision_ablation score --pairs "$VISION_DIR/pairs.json" \
  --output "$VISION_DIR/comparison.json" --historical-dir "$ANSWER_RUN"
```

冒烟检查可指定 `--pairs-per-direction 1`，并使用单独输出目录。运行一半时，每对结果都会独立保存。若中断，用相同参数在原目录重跑即可续接。单个输出目录只运行一个推理进程。

| 条件 | 实际输入 |
|---|---|
| 正确六视角 | 题目加本场景的六张相机图 |
| 仅正前视角 | 同一题目加本场景的正前相机图 |
| 仅问题文字 | 同一题目，移除相机输入 |
| 互换六视角 | 同一题目加对方场景的六张图，仍以原场景标签评分 |

每道题首先检查回答是否以 Yes 或 No 开头，再与标签比较。无法提取的回答仍计入分母。`pair_both_correct` 统计一对题两个答案都正确的比例。仅文字时同一对的输入完全相同，因此确定性生成下两题全对率为零。互换条件与对应伙伴的正确六视角输入完全相同，复用其输出可以省去重复推理。互换条件的准确率与正确六视角相互关联，应侧重观察同题成对表现。

`comparison.json` 保存样本数、总体与各方向得分、生成设置与输入哈希。结论适用于抽取的感知存在题，正式横向比较仍需统一数据与评测条件。图片、案例目录和预测结果留在数据存放位置，Git 只跟踪代码和说明。
