"""用已保存的答案生成案例目录，并通过私有 Unix 套接字浏览。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random

from .data import CAMERAS, TASKS, iter_jsonl
from .eval import checked_predictions, normalize_answer, unique_rows
from .prepare import sha256_file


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


def create_app(catalog_path, image_root, ablation_path=None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    image_root = image_root.resolve(strict=True)
    cases = {case['case_number']: case for case in catalog['cases']}
    images = {}
    for number, case in cases.items():
        paths = [Path(item).resolve(strict=True) for item in case['images']]
        if any(not p.is_relative_to(image_root) or p.suffix.lower() not in ('.jpg', '.jpeg', '.png')
               or not p.is_file() for p in paths):
            raise ValueError(f'案例 {number} 包含不在图像目录内的图片')
        images[number] = paths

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
        visible = []
        for number, case in cases.items():
            payload = {key: val for key, val in case.items() if key != 'images'}
            payload['cameras'] = [{'name': name, 'url': f'/api/cases/{number}/images/{index}'}
                                  for index, name in enumerate(case['camera_names'])]
            visible.append(payload)
        return {'cases': visible, 'metrics': catalog['metrics']}

    @app.get('/api/cases/{number}/images/{index}')
    def case_image(number: int, index: int):
        paths = images.get(number)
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
    serve = commands.add_parser('serve', help='在私有套接字上启动案例页')
    serve.add_argument('--catalog', required=True, type=Path)
    serve.add_argument('--image-root', required=True, type=Path)
    serve.add_argument('--socket', required=True, type=Path)
    serve.add_argument('--ablation', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare_catalog(args.manifest, args.run, args.output, args.seed)
        return
    import uvicorn

    # /home 是多人共用服务器。将套接字放在只有当前用户可访问的目录内。
    private = args.socket.parent.resolve()
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    if private.stat().st_uid != os.getuid() or private.stat().st_mode & 0o077:
        parser.error('套接字目录应由当前用户拥有，且权限为 700')
    if args.socket.exists():
        parser.error('套接字已存在，请先检查服务是否在运行')
    app = create_app(args.catalog, args.image_root, args.ablation)
    uvicorn.run(app, uds=str(args.socket.resolve()), access_log=False)


if __name__ == '__main__':
    main()
