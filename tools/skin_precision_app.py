"""Local opt-in neural face-selection preview; the course app stays unchanged.

Run: python -m streamlit run tools/skin_precision_app.py
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import streamlit as st
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from beauty.core.config import load_module_config, load_pipeline_config
from beauty.core.pipeline import run_pipeline


def main():
    # Bound native parallelism in this local preview process; oversubscription
    # on many-core laptops makes small DNN/FFT workloads noticeably slower.
    cv2.setNumThreads(8)
    st.set_page_config(page_title='BeautyCam 高精度选区实验', layout='wide')
    st.title('BeautyCam 高精度选区实验')
    st.caption('高精度模式使用预训练 BiSeNet 深度学习模型。传统课程入口及默认配置保持原样。图片只在当前会话内存中处理。')
    with st.sidebar:
        mode = st.radio('分割方案', ['高精度 BiSeNet34', '传统课程方案'])
        uploaded = st.file_uploader('上传人脸照片', type=['jpg', 'jpeg', 'png', 'bmp'])
        samples = list(csv.DictReader((REPO / 'assets/evaluation_manifest.csv').read_text(encoding='utf-8-sig').splitlines()))
        ids = [s['sample_id'] for s in samples]
        sample = st.selectbox('或选择已有测试照片', ids, index=ids.index('6277'))
        st.divider()
        strength = st.slider('磨皮', 0.0, 1.0, .7, .05)
        gain = st.slider('亮度', 0.0, 1.0, .25, .05)
        temperature = st.slider('冷暖', -1.0, 1.0, 0.0, .1)
        balance = st.slider('皮肤白平衡强度', 0.0, 1.0, .3, .05)
        show_mask = st.checkbox('显示皮肤选区', True)
    payload = uploaded.getvalue() if uploaded is not None else (REPO / f'data/input/subset/images/{sample}.jpg').read_bytes()
    if len(payload) > 20 * 1024 * 1024:
        st.error('请选择不超过 20MB 的照片。')
        return
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error('无法解码这张图片。')
        return
    configs = {n: load_module_config(n) for n in ['skin_detect', 'exposure', 'smooth', 'freq_enhance', 'restore', 'color', 'metrics']}
    if mode.startswith('高精度'):
        configs['skin_detect'] = yaml.safe_load((REPO / 'config/skin_detect_neural.yaml').read_text(encoding='utf-8'))
    configs = deepcopy(configs)
    configs['smooth']['strength'] = strength
    configs['freq_enhance']['highpass_gain'] = max(.7, round(1.1 - .5 * strength, 3))
    configs['exposure']['gain'] = gain
    configs['color']['temperature'] = temperature
    configs['color']['skin_balance_strength'] = balance
    key = (hashlib.sha256(payload).hexdigest(), mode, strength, gain, temperature, balance)
    cached = st.session_state.get('precision_result')
    if cached is None or cached['key'] != key:
        started = time.perf_counter()
        with st.spinner('正在生成选区和美颜结果…'):
            result = run_pipeline(image, load_pipeline_config(), configs, mode='preview')
        elapsed = time.perf_counter() - started
        st.session_state['precision_result'] = {'key': key, 'result': result, 'seconds': elapsed}
    else:
        result, elapsed = cached['result'], cached['seconds']
    if not result.succeeded:
        st.error(result.error)
        st.code('python tools/fetch_face_parser.py --model bisenet_resnet_34')
        return
    columns = st.columns(3 if show_mask else 2)
    original, selected = columns[:2]
    original.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption='原图', use_column_width=True)
    if show_mask:
        mask_view = image.copy()
        chosen = result.skin_mask != 0
        mask_view[chosen] = (.6 * mask_view[chosen] + .4 * np.array([0, 220, 0])).astype(np.uint8)
        selected.image(cv2.cvtColor(mask_view, cv2.COLOR_BGR2RGB), caption='实际处理选区，包含鼻子', use_column_width=True)
        result_column = columns[2]
    else:
        result_column = selected
    result_column.image(cv2.cvtColor(result.final_bgr, cv2.COLOR_BGR2RGB), caption='处理后', use_column_width=True)
    st.caption(f'本次本地流水线耗时 {elapsed:.3f} 秒，不包含上传和浏览器绘制。没有人工标注的照片不显示准确率。')
    ok, encoded = cv2.imencode('.png', result.final_bgr)
    if ok:
        st.download_button('保存处理结果', encoded.tobytes(), 'beautycam_precision.png', 'image/png')


if __name__ == '__main__':
    main()
