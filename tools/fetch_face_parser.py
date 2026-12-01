"""Explicitly download one optional neural model and verify its pinned SHA256."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as fp:
        while chunk := fp.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def fetch(model: str, output: Path | None = None) -> Path:
    from beauty.face_parser import MODEL_CATALOG, model_path

    metadata = MODEL_CATALOG[model]
    target = output or model_path(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and digest(target) == metadata['sha256']:
        return target
    temporary = target.with_suffix('.onnx.part')
    offset = temporary.stat().st_size if temporary.exists() else 0
    if offset > metadata['bytes']:
        raise ValueError('模型下载分片大小异常，请检查 .onnx.part 文件')
    if offset < metadata['bytes']:
        headers = {'User-Agent': 'BeautyCam-optional-face-parser'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        request = urllib.request.Request(metadata['url'], headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            if offset and (response.status != 206 or not response.headers.get(
                    'Content-Range', '').startswith(f'bytes {offset}-')):
                raise ValueError('服务器未接受续传，已有分片已保留')
            with temporary.open('ab' if offset else 'wb') as fp:
                while chunk := response.read(128 * 1024):
                    fp.write(chunk)
    if temporary.stat().st_size != metadata['bytes'] or digest(temporary) != metadata['sha256']:
        raise ValueError('下载的模型大小或 SHA256 不匹配，未替换现有模型')
    temporary.replace(target)
    return target


def main(argv=None) -> int:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / 'src'))
    from beauty.face_parser import MODEL_CATALOG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODEL_CATALOG, default='bisenet_resnet_34')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    target = fetch(args.model, args.output)
    print(json.dumps({'model': args.model, 'path': str(target),
                      'sha256': digest(target), 'deep_learning': True}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
