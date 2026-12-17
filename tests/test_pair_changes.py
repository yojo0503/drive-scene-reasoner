import json

import pytest

from drivescene.case_browser import export_changes, pair_changes
from drivescene.data import iter_jsonl
from drivescene.prepare import sha256_file


def save(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


@pytest.fixture
def run(tmp_path):
    pairs = []
    for index in (1, 2):
        examples = [
            dict(id=f'{index}-{label}', label=label, question='Is there a car?',
                 scene_id=label, frame_id=str(index))
            for label in ('yes', 'no')
        ]
        pairs.append(dict(id=f'pair-{index}', direction='front', examples=examples))
    source = tmp_path / 'pairs.json'
    save(source, {'pairs': pairs})
    for variant in ('base', 'lora'):
        folder = tmp_path / variant
        folder.mkdir()
        save(folder / 'config.json', dict(pairs_sha256=sha256_file(source), model='demo',
             variant=variant, min_pixels=64, max_pixels=128, max_new_tokens=16, do_sample=False))
        for index, pair in enumerate(pairs):
            # 第一对两版都答 Yes，第二对原版都答 No、微调版都答 Yes。打乱预测顺序。
            text = 'No.' if index == 1 and variant == 'base' else 'Answer: Yes, a car.'
            rows = [dict(id=item['id'], six_views=text) for item in reversed(pair['examples'])]
            save(folder / (pair['id'] + '.json'), {'examples': rows})
    return tmp_path


def test_changes_by_id_and_annotations(run):
    frame_path = run / 'graphs.jsonl'
    graphs = []
    for row in pair_changes(run):
        info = {'<c1,CAM_FRONT,10,20>': {'2d_bbox': [0, 0, 20, 40], 'Category': 'Vehicle'}}
        graphs.append(dict(scene_id=row['scene_id'], frame_id=row['frame_id'],
                           frame_metadata={'key_object_infos': info}))
    frame_path.write_text(''.join(json.dumps(row) + '\n' for row in graphs), encoding='utf-8')
    path = run / 'changes.jsonl'
    export_changes(run, path, frame_path)
    rows = list(iter_jsonl(path))
    assert [row['outcome'] for row in rows] == ['both_match', 'both_miss', 'improved', 'regressed']
    assert rows[2]['base_label'] == 'no'
    assert rows[2]['lora'] == 'Answer: Yes, a car.'
    assert rows[2]['boxes'][0]['camera'] == 'CAM_FRONT'
    assert rows[2]['boxes'][0]['box'] == [0, 0, 20, 40]


@pytest.mark.parametrize('issue', ['missing', 'duplicate', 'unknown', 'unparsed'])
def test_prediction_problems(run, issue):
    path = run / 'base/pair-1.json'
    data = json.loads(path.read_text())
    examples = data['examples']
    if issue == 'missing':
        examples.pop()
    elif issue == 'duplicate':
        examples.append(examples[-1])
    elif issue == 'unknown':
        examples[-1]['id'] = 'unknown'
    else:
        examples[-1]['six_views'] = 'Unsure'
    save(path, data)
    if issue == 'unparsed':
        row = pair_changes(run)[0]
        assert row['outcome'] == 'unparsed'
        assert row['base_match'] is None
    else:
        with pytest.raises(ValueError, match='1-yes'):
            pair_changes(run)


def test_pair_manifest_changed(run):
    source = run / 'pairs.json'
    source.write_text(source.read_text() + '\n')
    with pytest.raises(ValueError, match='清单'):
        pair_changes(run)
