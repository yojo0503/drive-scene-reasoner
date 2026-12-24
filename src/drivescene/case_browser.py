"""用已保存的答案生成案例目录，并通过私有 Unix 套接字浏览。"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from .data import CAMERAS, TASKS, iter_jsonl
from .eval import checked_predictions, normalize_answer, unique_rows
from .prepare import sha256_file
from .vision_ablation import VARIANTS, parse_label


OUTCOMES = ('improved', 'regressed', 'both_miss', 'both_match')
ASSETS = Path(__file__).with_name('case_assets')


def outcome(base_match, lora_match):
    if base_match:
        return 'both_match' if lora_match else 'regressed'
    return 'improved' if lora_match else 'both_miss'


def prepare_catalog(manifest, run, output, seed):
    plan = json.loads((run / 'plan.json').read_text(encoding='utf-8'))
    if sha256_file(manifest) != plan['source_manifest_sha256']:
        raise ValueError('数据清单的哈希与已完成的推理任务不一致')
    refs = unique_rows(iter_jsonl(manifest), '验证集')
    base = checked_predictions(refs, run / 'base/predictions.jsonl')
    lora = checked_predictions(refs, run / 'lora/predictions.jsonl')
    if set(base) != set(refs) or set(lora) != set(refs):
        raise ValueError('已有预测未完整覆盖验证集')
    rng = random.Random(seed)
    seen_scenes = set()
    cases = []
    for task in TASKS:
        groups = {name: [] for name in OUTCOMES}
        for key, row in refs.items():
            if row['task'] != task or tuple(row['camera_names']) != CAMERAS or len(row['images']) != 6:
                continue
            truth = normalize_answer(row['answer'])
            matching = (normalize_answer(base[key]) == truth, normalize_answer(lora[key]) == truth)
            groups[outcome(*matching)].append((key, matching))
        # 每类先选取各一种结果，再补足五条。优先选此前没出现过的场景。
        for name in groups:
            groups[name].sort()
            rng.shuffle(groups[name])
        for name in (*OUTCOMES, 'improved'):
            pool = groups[name] or max(groups.values(), key=len)
            if not pool:
                raise ValueError(f'{task} 案例数量不足')
            index = next((i for i, (key, _) in enumerate(pool) if refs[key]['scene_id'] not in seen_scenes), 0)
            key, (base_match, lora_match) = pool.pop(index)
            row = refs[key]
            seen_scenes.add(row['scene_id'])
            case = {field: row[field] for field in ('id', 'task', 'question', 'answer', 'camera_names', 'images')}
            case.update(case_number=len(cases) + 1, base=base[key], lora=lora[key], base_match=base_match,
                        lora_match=lora_match, outcome=outcome(base_match, lora_match))
            cases.append(case)
    reports = json.loads((run / 'comparison.json').read_text(encoding='utf-8'))
    catalog = {'cases': cases, 'metrics': {name: reports[name]['overall'] for name in ('base', 'lora')},
               'source_manifest_sha256': plan['source_manifest_sha256'], 'seed': seed}
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(catalog, ensure_ascii=False), encoding='utf-8')
    temp.replace(output)
    print(f'已准备 {len(cases)} 个案例，来自 {len(seen_scenes)} 个不同场景')


def pair_changes(run):
    """按样本编号对齐六视角预测，保持题对中原来的场景顺序。"""
    source = run / 'pairs.json'
    digest = sha256_file(source)
    pairs = json.loads(source.read_text(encoding='utf-8'))['pairs']
    unique_rows(pairs, '题对')
    unique_rows((item for pair in pairs for item in pair['examples']), '题目')
    settings = []
    for variant in VARIANTS:
        config = json.loads((run / variant / 'config.json').read_text(encoding='utf-8'))
        if config['pairs_sha256'] != digest or config['variant'] != variant:
            raise ValueError(f'{variant} 的预测与题对清单不一致')
        settings.append(tuple(config[k] for k in (
            'model', 'min_pixels', 'max_pixels', 'max_new_tokens', 'do_sample')))
    if settings[0] != settings[1]:
        raise ValueError('两组推理设置不同')

    rows = []
    for pair in pairs:
        examples = pair['examples']
        pair_id = pair['id']
        if (len(examples) != 2 or {x['label'] for x in examples} != {'yes', 'no'}
                or examples[0]['question'] != examples[1]['question']
                or Path(pair_id).name != pair_id):
            raise ValueError(f'无效题对 {pair_id}')
        expected = {x['id'] for x in examples}
        predictions = {}
        for variant in VARIANTS:
            path = run / variant / f'{pair_id}.json'
            data = json.loads(path.read_text(encoding='utf-8'))['examples'] if path.is_file() else []
            indexed = unique_rows(data, f'{variant}/{pair_id}')
            if expected != set(indexed):
                raise ValueError(f'{variant}/{pair_id} 预测缺失 {sorted(expected - indexed.keys())}，'
                                 f'多余 {sorted(indexed.keys() - expected)}')
            predictions[variant] = indexed
        for position, example in enumerate(examples, 1):
            row = dict(example, pair_id=pair_id, position=position, direction=pair['direction'],
                       answer=example['label'].capitalize(), case_number=len(rows) + 1)
            for variant in VARIANTS:
                raw = predictions[variant][row['id']].get('six_views')
                if not isinstance(raw, str):
                    raise ValueError(f"{variant} 缺少六视角回答 {row['id']}")
                label = parse_label(raw)
                row[variant] = raw
                row[f'{variant}_label'] = label
                row[f'{variant}_match'] = None if label is None else label == row['label']
            matches = (row['base_match'], row['lora_match'])
            row['outcome'] = 'unparsed' if None in matches else outcome(*matches)
            rows.append(row)
    return rows


def add_annotations(rows, graphs):
    """只保留公开到案例页所需的相机、框和类别，框编号仅在当前帧有效。"""
    wanted = {(row['scene_id'], row['frame_id']) for row in rows}
    annotations = {}
    for frame in iter_jsonl(graphs):
        key = (frame['scene_id'], frame['frame_id'])
        if key not in wanted:
            continue
        if key in annotations:
            raise ValueError(f'图像标注重复 {key}')
        boxes = []
        for name, info in frame['frame_metadata'].get('key_object_infos', {}).items():
            parts = name.strip('<>').split(',')
            bbox = info.get('2d_bbox')
            if len(parts) < 2 or parts[1] not in CAMERAS or not bbox or len(bbox) != 4:
                continue
            boxes.append({'camera': parts[1], 'object': parts[0], 'box': bbox,
                          'category': info.get('Category', '')})
        annotations[key] = boxes
    if wanted != annotations.keys():
        raise ValueError(f'标注中缺少 {len(wanted - annotations.keys())} 个场景帧')
    for row in rows:
        row['boxes'] = annotations[row['scene_id'], row['frame_id']]


def export_changes(run, output, graphs=None):
    rows = pair_changes(run)
    if graphs:
        add_annotations(rows, graphs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=output.parent, encoding='utf-8', delete=False) as temp:
        for row in rows:
            temp.write(json.dumps(row, ensure_ascii=False) + '\n')
    Path(temp.name).replace(output)
    print(f"已导出 {len(rows)} 道题，分类统计 {dict(Counter(r['outcome'] for r in rows))}")


def create_app(catalog_path, image_root, ablation_path=None, changes_path=None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    image_root = image_root.resolve(strict=True)
    groups = {'cases': catalog['cases'], 'changes': list(iter_jsonl(changes_path)) if changes_path else []}
    images = {}
    visible = {'cases': [], 'changes': []}
    for group, records in groups.items():
        for case in records:
            number = case['case_number']
            paths = [Path(item).resolve(strict=True) for item in case['images']]
            if (len(paths) != len(case['camera_names']) or (group, number) in images
                    or any(not p.is_relative_to(image_root) or p.suffix.lower() not in ('.jpg', '.jpeg', '.png')
                           or not p.is_file() for p in paths)):
                raise ValueError(f'案例 {group}/{number} 图片或编号无效')
            images[group, number] = paths
            payload = {key: val for key, val in case.items() if key != 'images'}
            payload['cameras'] = [{'name': name, 'url': f'/api/{group}/{number}/images/{index}'}
                                  for index, name in enumerate(case['camera_names'])]
            visible[group].append(payload)

    app = FastAPI(title='驾驶场景案例库', docs_url=None, redoc_url=None, openapi_url=None)
    headers = {'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff',
               'Content-Security-Policy': "default-src 'self'; object-src 'none'; frame-ancestors 'none'"}

    @app.middleware('http')
    async def add_headers(request, call_next):
        response = await call_next(request)
        response.headers.update(headers)
        return response

    @app.get('/')
    def index():
        return FileResponse(ASSETS / 'index.html', media_type='text/html')

    @app.get('/api/cases')
    def list_cases():
        return {'cases': visible['cases'], 'metrics': catalog['metrics'],
                'has_changes': bool(visible['changes'])}

    @app.get('/api/changes')
    def list_changes():
        return {'cases': visible['changes']}

    @app.get('/api/{group}/{number}/images/{index}')
    def case_image(group: str, number: int, index: int):
        paths = images.get((group, number))
        if paths is None or not 0 <= index < len(paths):
            raise HTTPException(status_code=404, detail='图片不存在')
        return FileResponse(paths[index])

    @app.get('/api/ablation')
    def ablation():
        if not ablation_path or not ablation_path.is_file():
            return {'available': False}
        result = json.loads(ablation_path.read_text(encoding='utf-8'))
        return {'available': True, 'questions': result['questions'], 'pairs': result['pairs'],
                'models': result['models']}

    app.mount('/assets', StaticFiles(directory=ASSETS), name='assets')
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    prepare = commands.add_parser('prepare', help='从已有预测中整理二十个代表性案例')
    prepare.add_argument('--manifest', required=True, type=Path)
    prepare.add_argument('--run', required=True, type=Path)
    prepare.add_argument('--output', required=True, type=Path)
    prepare.add_argument('--seed', default=42, type=int)
    changes = commands.add_parser('changes', help='逐题对齐两版模型的六视角回答')
    changes.add_argument('--run', required=True, type=Path)
    changes.add_argument('--output', required=True, type=Path)
    changes.add_argument('--graphs', type=Path, help='可选的 frame_graphs.jsonl，用于显示关键物体框')
    serve = commands.add_parser('serve', help='在私有套接字上启动案例页')
    serve.add_argument('--catalog', required=True, type=Path)
    serve.add_argument('--image-root', required=True, type=Path)
    serve.add_argument('--socket', required=True, type=Path)
    serve.add_argument('--ablation', type=Path)
    serve.add_argument('--changes', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare_catalog(args.manifest, args.run, args.output, args.seed)
        return
    if args.mode == 'changes':
        export_changes(args.run, args.output, args.graphs)
        return
    import uvicorn

    # /home 是多人共用服务器。将套接字放在只有当前用户可访问的目录内。
    private = args.socket.parent.resolve()
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    if private.stat().st_uid != os.getuid() or private.stat().st_mode & 0o077:
        parser.error('套接字目录应由当前用户拥有，且权限为 700')
    if args.socket.exists():
        parser.error('套接字已存在，请先检查服务是否在运行')
    app = create_app(args.catalog, args.image_root, args.ablation, args.changes)
    uvicorn.run(app, uds=str(args.socket.resolve()), access_log=False)


if __name__ == '__main__':
    main()
