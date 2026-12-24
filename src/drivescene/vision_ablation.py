"""在相同题目、相反答案的场景对上检查模型是否使用图像。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import time

from .data import CAMERAS, iter_jsonl
from .eval import checked_predictions, unique_rows
from .prepare import sha256_file


DIRECTIONS = ('front', 'front_left', 'front_right', 'back', 'back_left', 'back_right')
VARIANTS = ('base', 'lora')
CONDITIONS = ('six_views', 'front_only', 'text_only', 'swapped_views')
INPUT_FIELDS = ('id', 'task', 'question', 'camera_names', 'images')


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def direction_of(question):
    tokens = set(re.findall(r'[a-z]+', question.lower()))
    front = bool(tokens & {'front', 'ahead'})
    back = bool(tokens & {'rear', 'behind', 'back'})
    left, right = 'left' in tokens, 'right' in tokens
    if front == back or (left and right):
        return None
    return ('front' if front else 'back') + ('_left' if left else '_right' if right else '')


def prepare(manifest, output, pairs_per_direction, seed):
    # 仅从经哈希校验、按场景划出的验证集中抽题，避免使用模型输出挑选样本。
    report = json.loads((manifest.parent / 'preparation.json').read_text(encoding='utf-8'))
    digest = sha256_file(manifest)
    if report['artifact_sha256'].get(manifest.name) != digest:
        raise ValueError('验证集清单与数据准备记录不一致')
    candidates = defaultdict(lambda: {'yes': [], 'no': []})
    for row in iter_jsonl(manifest):
        if report['split_by_scene'].get(row['scene_id']) != 'val':
            raise ValueError('验证集清单中混入了非验证场景')
        question = row['question']
        answer = (row.get('answer') or '').strip().lower().rstrip('.')
        if (row['task'] != 'perception' or answer not in ('yes', 'no')
                or not re.match(r'^(is there|are there|do you see)\b', question, re.I)
                or tuple(row['camera_names']) != CAMERAS or len(row['images']) != 6):
            continue
        direction = direction_of(question)
        if direction:
            candidates[direction, question][answer].append(row)

    rng = random.Random(seed)
    pairs = []
    used_frames = set()
    scene_counts = Counter()
    for direction in DIRECTIONS:
        questions = sorted(q for d, q in candidates if d == direction)
        rng.shuffle(questions)
        count = 0
        for question in questions:
            group = candidates[direction, question]
            matches = [
                (yes, no) for yes in group['yes'] for no in group['no']
                if yes['scene_id'] != no['scene_id']
                and not {yes['frame_id'], no['frame_id']} & used_frames
            ]
            if not matches:
                continue
            rng.shuffle(matches)
            yes, no = min(matches, key=lambda p: sum(scene_counts[r['scene_id']] for r in p))
            examples = []
            for label, row in [('yes', yes), ('no', no)]:
                sample = {key: row[key] for key in INPUT_FIELDS}
                sample.update(label=label, scene_id=row['scene_id'], frame_id=row['frame_id'])
                if not all(Path(path).is_file() for path in sample['images']):
                    raise FileNotFoundError('所选场景缺少相机图像')
                examples.append(sample)
                used_frames.add(row['frame_id'])
                scene_counts[row['scene_id']] += 1
            pairs.append({'id': f'pair-{len(pairs) + 1:03}', 'direction': direction, 'examples': examples})
            count += 1
            if count == pairs_per_direction:
                break
        if count != pairs_per_direction:
            raise ValueError(f'{direction} 无法配齐 {pairs_per_direction} 对题目')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {'manifest': str(manifest.resolve()), 'manifest_sha256': digest, 'seed': seed,
                        'scene_count': len(scene_counts), 'pairs': pairs})


def input_sample(example, front_only=False):
    # 不把标准答案、场景编号或图元数据交给模型。
    sample = {key: example[key] for key in INPUT_FIELDS}
    if front_only:
        index = example['camera_names'].index('CAM_FRONT')
        sample.update(camera_names=['CAM_FRONT'], images=[example['images'][index]])
    return sample


def run(args):
    from .infer import QwenVLReasoner

    data = json.loads(args.pairs.read_text(encoding='utf-8'))
    adapter = str(Path(args.adapter).resolve()) if args.adapter else None
    inputs = {'pairs_sha256': sha256_file(args.pairs), 'model': str(Path(args.model).resolve()),
              'adapter': adapter, 'min_pixels': args.min_pixels, 'max_pixels': args.max_pixels,
              'max_new_tokens': args.max_new_tokens, 'do_sample': False, 'variant': args.variant}
    if adapter:
        inputs['adapter_sha256'] = sha256_file(Path(adapter) / 'adapter_model.safetensors')
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != inputs:
        raise ValueError('续跑参数与既有结果不一致，请使用新目录')
    write_json(config_path, inputs)
    pending = [pair for pair in data['pairs'] if not (args.output / f"{pair['id']}.json").is_file()]
    if not pending:
        return
    print(f'正在加载 {args.variant} 模型，还有 {len(pending)} 对', flush=True)
    model = QwenVLReasoner(args.model, adapter_path=adapter, device_map='cuda:0', local_files_only=True,
                          min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    for index, pair in enumerate(pending, 1):
        examples = pair['examples']
        if (examples[0]['question'] != examples[1]['question'] or examples[0]['task'] != examples[1]['task']
                or examples[0]['camera_names'] != examples[1]['camera_names']):
            raise ValueError('场景对的题目和相机顺序必须完全一致')
        results = [{'id': x['id']} for x in examples]
        durations = {}
        for condition in ('six_views', 'front_only', 'text_only'):
            start = time.monotonic()
            if condition == 'text_only':
                answer = model.generate_text_only(examples[0]['task'], examples[0]['question'], args.max_new_tokens)
                outputs = (answer, answer)
            else:
                outputs = [model.generate(input_sample(x, condition == 'front_only'), args.max_new_tokens)
                           for x in examples]
            for result, answer in zip(results, outputs):
                result[condition] = answer
            durations[condition] = round(time.monotonic() - start, 3)
        # 互换同一题的六张图后，输入与对方在正确六视角条件中的输入逐项相同。
        results[0]['swapped_views'] = results[1]['six_views']
        results[1]['swapped_views'] = results[0]['six_views']
        write_json(args.output / f"{pair['id']}.json", {'examples': results, 'seconds': durations})
        print(f'{args.variant} {index}/{len(pending)} 对完成', flush=True)


def parse_label(answer):
    # 接受裸 Yes/No 和先说 Yes/No 再解释的回答。其他回答记为未提取。
    match = re.match(r'^\s*(?:\*{1,2})?(?:answer\s*:\s*)?(?:\*{1,2})?(yes|no)\b', answer, re.I)
    return match.group(1).lower() if match else None


def evaluate_scope(pairs, predictions):
    scores = {}
    for condition in CONDITIONS:
        counts = Counter()
        for pair in pairs:
            correct = []
            labels = []
            for example, result in zip(pair['examples'], predictions[pair['id']]):
                raw = result[condition]
                label = parse_label(raw)
                labels.append(label)
                correct.append(label == example['label'])
                counts['unparsed'] += label is None
                counts['exact'] += raw.strip().lower().rstrip('.') == example['label']
            counts['correct'] += sum(correct)
            counts['both_correct'] += all(correct)
            counts['different_binary_labels'] += None not in labels and labels[0] != labels[1]
        n = len(pairs) * 2
        scores[condition] = {'count': n, 'correct': counts['correct'], 'unparsed': counts['unparsed'],
                             'accuracy': counts['correct'] / n, 'exact_match': counts['exact'] / n,
                             'pair_both_correct': counts['both_correct'] / len(pairs),
                             'pair_opposite_answers': counts['different_binary_labels'] / len(pairs)}
    return scores


def score(pairs_file, output, historical_dir):
    dataset = json.loads(pairs_file.read_text(encoding='utf-8'))
    pairs = dataset['pairs']
    scopes = {'all': pairs, **{d: [p for p in pairs if p['direction'] == d] for d in DIRECTIONS}}
    report = {'pairs': len(pairs), 'questions': len(pairs) * 2, 'scenes': dataset['scene_count'],
              'seed': dataset['seed'], 'pairs_sha256': sha256_file(pairs_file), 'models': {}}
    configs = {}
    for variant in VARIANTS:
        directory = output.parent / variant
        config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
        if config['pairs_sha256'] != report['pairs_sha256'] or config['variant'] != variant:
            raise ValueError('预测与当前配对清单不匹配')
        configs[variant] = config
        results = {}
        for pair in pairs:
            rows = json.loads((directory / f"{pair['id']}.json").read_text(encoding='utf-8'))['examples']
            if [r['id'] for r in rows] != [r['id'] for r in pair['examples']]:
                raise ValueError('场景对预测未与样本 ID 对齐')
            results[pair['id']] = rows
        report['models'][variant] = {scope: evaluate_scope(group, results) for scope, group in scopes.items()}
    comparable = ('model', 'min_pixels', 'max_pixels', 'max_new_tokens', 'do_sample')
    if any(configs['base'][key] != configs['lora'][key] for key in comparable):
        raise ValueError('两组推理设置不同')
    if historical_dir:
        # 保存同批题在之前 512-token 实验中的六视角分数，便于核对截断设置的影响。
        report['historical_six_views'] = {}
        for variant in VARIANTS:
            refs = unique_rows(iter_jsonl(dataset['manifest']))
            old = checked_predictions(refs, historical_dir / variant / 'predictions.jsonl')
            samples = [x for p in pairs for x in p['examples']]
            report['historical_six_views'][variant] = sum(parse_label(old[x['id']]) == x['label'] for x in samples) / len(samples)
    report['settings'] = configs
    write_json(output, report)
    print(f'已完成 {report["questions"]} 题的对照评分', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    setup = commands.add_parser('prepare', help='选择固定的验证场景对')
    setup.add_argument('--manifest', type=Path, required=True)
    setup.add_argument('--output', type=Path, required=True)
    setup.add_argument('--pairs-per-direction', type=int, choices=range(1, 9), default=8)
    setup.add_argument('--seed', type=int, default=42)
    infer = commands.add_parser('infer', help='运行单个模型，逐对保存，可续跑')
    infer.add_argument('--pairs', type=Path, required=True)
    infer.add_argument('--output', type=Path, required=True)
    infer.add_argument('--variant', choices=VARIANTS, required=True)
    infer.add_argument('--model', required=True)
    infer.add_argument('--adapter')
    infer.add_argument('--min-pixels', type=int, default=65536)
    infer.add_argument('--max-pixels', type=int, default=131072)
    infer.add_argument('--max-new-tokens', type=int, default=128)
    evaluate = commands.add_parser('score', help='汇总两个模型的答题结果')
    evaluate.add_argument('--pairs', type=Path, required=True)
    evaluate.add_argument('--output', type=Path, required=True)
    evaluate.add_argument('--historical-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.manifest, args.output, args.pairs_per_direction, args.seed)
    elif args.mode == 'infer':
        if (args.variant == 'lora') != bool(args.adapter):
            parser.error('只有 lora 组必须提供 adapter')
        run(args)
    else:
        score(args.pairs, args.output, args.historical_dir)


if __name__ == '__main__':
    main()
