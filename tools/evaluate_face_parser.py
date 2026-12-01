"""Compare the optional neural M1 with the unchanged traditional path on all 40 images.

This is calibration, NOT a held-out neural benchmark: pretrained dataset overlap is unknown.
Both the original skin-only GT protocol and skin+nose beauty protocol are kept explicit.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
import yaml


def read(path: Path, flag=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flag)
    if image is None:
        raise ValueError(f'Cannot decode {path.name}')
    return image


def write(path: Path, image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError(f'Cannot encode {path.name}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def score(pred, gt):
    p, g = pred != 0, gt != 0
    if not np.any(g):
        return None, None
    tp = int(np.count_nonzero(p & g))
    return tp / int(np.count_nonzero(p | g)), tp / int(g.sum())


def overlay(image, mask):
    out = image.copy()
    selected = mask != 0
    out[selected] = (.6 * out[selected] + .4 * np.array([0, 220, 0])).astype(np.uint8)
    return out


def enhance(image, mask, configs):
    from beauty.modules import exposure, smooth, freq_enhance, color
    out = image.copy()
    for name, module in [('exposure', exposure), ('smooth', smooth),
                         ('freq_enhance', freq_enhance), ('color', color)]:
        out = module.process(out, mask, configs[name])
    return out


def save_case(output, sample, image, old_mask, new_mask, configs):
    old_final = enhance(image, old_mask, configs)
    new_final = enhance(image, new_mask, configs)
    write(output / 'originals' / f'{sample}.png', image)
    write(output / 'old_masks' / f'{sample}.png', old_mask)
    write(output / 'predictions' / f'{sample}.png', new_mask)
    write(output / 'old_final' / f'{sample}.png', old_final)
    write(output / 'final' / f'{sample}.png', new_final)
    tiles = []
    for label, value in [('Original', image), ('Previous mask', overlay(image, old_mask)),
                         ('New mask', overlay(image, new_mask)), ('New result', new_final)]:
        value = cv2.resize(value, (300, 300), interpolation=cv2.INTER_AREA)
        value = cv2.copyMakeBorder(value, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 245, 245))
        cv2.putText(value, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (25, 25, 25), 1)
        tiles.append(value)
    write(output / 'figures' / f'{sample}.png', np.hstack(tiles))
    return new_final


def evaluate(args):
    from beauty.modules.skin_detect import detect_skin
    from beauty.face_parser import MODEL_CATALOG, load_parser
    repo = Path(__file__).resolve().parents[1]
    output = args.output
    if output.exists():
        raise ValueError('Use a fresh output directory; existing evidence is preserved')
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if cfg.get('backend') != 'bisenet' or not cfg.get('neural', {}).get('include_nose', True):
        raise ValueError('The evaluated operational mask must include the nose')
    traditional = yaml.safe_load((repo / 'config/skin_detect.yaml').read_text(encoding='utf-8'))
    if traditional.get('backend', 'traditional') != 'traditional':
        raise ValueError('The baseline must remain traditional')
    core_cfg = deepcopy(cfg)
    core_cfg.setdefault('neural', {})['include_nose'] = False
    configs = {name: yaml.safe_load((repo / f'config/{name}.yaml').read_text(encoding='utf-8'))
               for name in ['exposure', 'smooth', 'freq_enhance', 'color']}
    rows = list(csv.DictReader(args.manifest.read_text(encoding='utf-8-sig').splitlines()))
    ids = [r['sample_id'] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Manifest is empty or contains duplicates')
    for sample in ids:
        if not sample.isascii() or not sample.isdecimal():
            raise ValueError('Invalid sample ID')
        for directory, ext in [('images', '.jpg'), ('masks', '.png'), ('skin_masks', '.png')]:
            if not (args.data_root / directory / (sample + ext)).is_file():
                raise FileNotFoundError(f'Missing {sample} {directory}')
    output.mkdir(parents=True)
    cv2.setNumThreads(args.threads)
    started = time.perf_counter()
    load_parser(cfg.get('neural', {}))
    model_load_seconds = time.perf_counter() - started
    records = []
    for index, sample in enumerate(ids):
        image = read(args.data_root / 'images' / f'{sample}.jpg')
        start = time.perf_counter()
        old = detect_skin(image, traditional)
        old_seconds = time.perf_counter() - start
        start = time.perf_counter()
        new = detect_skin(image, cfg)
        new_seconds = time.perf_counter() - start
        core = detect_skin(image, core_cfg)
        # GT is loaded after predictions, never passed to detection or enhancement.
        labels = read(args.data_root / 'masks' / f'{sample}.png', cv2.IMREAD_GRAYSCALE)
        labels = cv2.resize(labels, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        gt_skin = labels == 1
        gt_beauty = np.isin(labels, [1, 2])
        original_gt = read(args.data_root / 'skin_masks' / f'{sample}.png', cv2.IMREAD_GRAYSCALE)
        original_gt = cv2.resize(original_gt, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        if not np.array_equal(gt_skin, original_gt != 0):
            raise ValueError('Semantic skin class disagrees with the frozen skin_masks GT')
        old_skin, old_recall = score(old, gt_skin)
        new_skin, new_recall = score(new, gt_skin)
        core_skin, core_recall = score(core, gt_skin)
        old_beauty, _ = score(old, gt_beauty)
        new_beauty, beauty_recall = score(new, gt_beauty)
        protected = np.isin(labels, [4, 5, 6, 7, 10, 11, 12])
        record = {'sample_id': sample, 'old_iou_original_protocol': old_skin,
                  'new_iou_original_protocol': new_skin, 'old_skin_recall': old_recall,
                  'new_skin_recall': new_recall, 'diagnostic_skin_class_iou': core_skin,
                  'diagnostic_skin_class_recall': core_recall, 'old_beauty_iou': old_beauty,
                  'new_beauty_iou': new_beauty, 'new_beauty_recall': beauty_recall,
                  'nose_recall': float((new[labels == 2] != 0).mean()) if np.any(labels == 2) else None,
                  'protected_selected_fraction': float((new[protected] != 0).mean()) if np.any(protected) else None,
                  'traditional_seconds': old_seconds, 'neural_seconds': new_seconds}
        records.append(record)
        save_case(output, sample, image, old, new, configs)
        print(f'{index+1}/{len(ids)} {sample}: original {old_skin:.4f}->{new_skin:.4f}; beauty {old_beauty:.4f}->{new_beauty:.4f}', flush=True)
    keys = list(records[0])
    with (output / 'samples.csv').open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    macro = {key: float(np.mean([r[key] for r in records if r[key] is not None]))
             for key in keys if key != 'sample_id'}
    extra_ids = []
    if args.extra_input:
        for path in sorted(args.extra_input.glob('*.jpg')):
            sample = 'extra_' + path.stem
            image = read(path)
            old, new = detect_skin(image, traditional), detect_skin(image, cfg)
            save_case(output, sample, image, old, new, configs)
            extra_ids.append(sample)
    summary = {
        'scope': 'fixed 40 calibration; extra photos are visual-only without GT',
        'deep_learning': True,
        'dataset_overlap': 'BiSeNet was trained on CelebAMask-HQ; overlap with these 40 is unknown. Not a held-out benchmark.',
        'protocols': {'original': 'Operational skin+nose mask vs unchanged skin_masks (class 1) GT',
                      'beauty': 'Operational skin+nose mask vs semantic GT classes 1+2',
                      'diagnostic': 'Predicted skin class alone vs class 1 GT; excludes predicted nose and is not operational beauty output'},
        'config': cfg, 'traditional_config': traditional, 'enhancement_configs': configs,
        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'model': MODEL_CATALOG[cfg['neural']['model']],
        'source_sha256': {path: hashlib.sha256((repo / path).read_bytes()).hexdigest()
                          for path in ['src/beauty/face_parser.py', 'src/beauty/modules/skin_detect.py',
                                       'tools/evaluate_face_parser.py']},
        'environment': {'platform': platform.platform(), 'python': sys.version.split()[0],
                        'opencv': cv2.__version__, 'numpy': np.__version__, 'opencv_threads': args.threads},
        'samples': len(records), 'extra_visual_samples': extra_ids,
        'model_load_seconds': model_load_seconds, 'macro': macro,
        'all_40_original_iou_improved': all(r['new_iou_original_protocol'] > r['old_iou_original_protocol'] for r in records),
        'worst_beauty_samples': sorted(records, key=lambda r: r['new_beauty_iou'])[:4],
    }
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    cards = []
    for sample in ids + extra_ids:
        cards.append(f'<section><h2>{html.escape(sample)}</h2><a href="figures/{sample}.png"><img src="figures/{sample}.png"></a>'
                     f'<p><a href="originals/{sample}.png">原图</a> · <a href="old_final/{sample}.png">旧选区增强结果</a> · '
                     f'<a href="final/{sample}.png">新选区增强结果</a> · <a href="predictions/{sample}.png">新掩码</a></p></section>')
    page = '<!doctype html><meta charset="utf-8"><title>BeautyCam 分割改进实测</title><style>body{font-family:system-ui;background:#f4f6f8;max-width:1250px;margin:auto;padding:24px;color:#17212b}section{background:white;padding:16px;margin:20px 0;border-radius:12px}img{width:100%;height:auto}a{color:#17695e}p{line-height:1.7}</style>'
    page += '<h1>BeautyCam 高精度分割实测</h1><p>从左到右：原图、传统选区、新选区、新选区增强结果。新旧结果使用完全相同的后续参数。此增强模式使用深度学习；固定40张与预训练数据可能重合，不能作为独立泛化测试。</p>'
    page += '<p>原协议 IoU：{:.2%} → {:.2%}；皮肤＋鼻子 IoU：{:.2%} → {:.2%}。诊断皮肤类 IoU：{:.2%}，该值不代表含鼻子的实际输出。</p>'.format(macro['old_iou_original_protocol'], macro['new_iou_original_protocol'], macro['old_beauty_iou'], macro['new_beauty_iou'], macro['diagnostic_skin_class_iou'])
    (output / 'index.html').write_text(page + ''.join(cards), encoding='utf-8')
    return summary


def main(argv=None):
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / 'src'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=repo / 'data/input/subset')
    parser.add_argument('--manifest', type=Path, default=repo / 'assets/evaluation_manifest.csv')
    parser.add_argument('--config', type=Path, default=repo / 'config/skin_detect_neural.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra-input', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args(argv)
    summary = evaluate(args)
    print(json.dumps({'output': str(args.output), 'macro': summary['macro'],
                      'all_40_original_iou_improved': summary['all_40_original_iou_improved']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
