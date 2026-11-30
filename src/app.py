# -*- coding: utf-8 -*-
"""app.py —— Streamlit 薄入口（A 独占）。

桌面三栏（工具 / 画布 / 参数）。窄屏（≤768px，iPhone 14 Pro 393×852pt）
改为预览钉在上方、调节在下方；未上传时只保留选择照片。
对比为点按切换原图与效果，图片不拦截页面滑动。
参数调节即实时重算预览（结果以图片内容哈希 + 参数组合缓存）。

只调用 core 层。约束（对齐 arch 第 6 节、design 2.5）：
- 上传原图仅在本地进程内存处理，不自动持久化，须用户显式导出；
- UI 覆盖只作用于当前 run，不回写 YAML；
- 无 GT 时不显示参考型客观质量分数。
界面文案面向最终用户，不展示内部算法/指标术语。
"""

from __future__ import annotations

import base64
import hashlib
import io

import cv2
import numpy as np
import streamlit as st
from streamlit.components.v1 import html as st_component_html

from beauty.core.config import load_module_config, load_pipeline_config
from beauty.core.pipeline import run_pipeline

_MODULES = ["skin_detect", "exposure", "smooth", "freq_enhance", "restore", "color", "metrics"]
_MAX_UPLOAD_MB = 20
# 滑块默认值。恢复默认在控件创建前写回 session_state。
_SLIDER_DEFAULTS = {
    "bc_smooth": 0.7,
    "bc_exposure": 0.25,
    "bc_color_temp": 0.0,
    "bc_skin_warmth": 0.3,
}
# 桌面中栏按约 640px 宽估算预览高度，并封顶，避免竖图把画布撑出视口。
_PREVIEW_WIDTH = 640
_MAX_PREVIEW_H = 640
_COMPARE_CHROME = 86


def _decode(uploaded) -> np.ndarray | None:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


@st.cache_resource(show_spinner=False)
def _load_configs() -> tuple[dict, dict[str, dict]]:
    pipeline_cfg = load_pipeline_config()
    module_cfgs = {n: load_module_config(n) for n in _MODULES}
    return pipeline_cfg, module_cfgs


def _consume_reset() -> None:
    """恢复默认：须在滑块实例化之前写回，不能在同一轮里改已创建的控件。"""
    if not st.session_state.get("bc_reset"):
        return
    for key, value in _SLIDER_DEFAULTS.items():
        st.session_state[key] = value
    st.session_state["bc_reset"] = False


def _inject_css() -> None:
    """局部样式：仅作用于自定义 bc-* 类与稳定属性选择器，全部引用 design Token。"""
    st.markdown(
        """
<style>
:root{
  --bc-bg-base:#FAF7F4;
  --bc-bg-surface:#FFFFFF;
  --bc-text-primary:#2B2622;
  --bc-text-secondary:#6B6259;
  --bc-accent:#E8A598;
  --bc-accent-hover:#D98E80;
  --bc-accent-active:#C57A6C;
  --bc-text-on-accent:#2B2622;
  --bc-border:#E6DFD8;
  --bc-border-strong:#8A8178;
  --bc-focus:#0B2E59;
  --bc-success:#3E7857;
  --bc-danger:#B23A48;
}
.bc-brand{display:flex;align-items:center;gap:12px;padding:4px 4px 14px 4px;
  border-bottom:1px solid var(--bc-border);margin-bottom:14px;}
.bc-logo{width:46px;height:46px;flex:0 0 46px;border-radius:10px;background:var(--bc-accent);
  color:var(--bc-text-on-accent);display:flex;align-items:center;justify-content:center;
  font-size:24px;line-height:32px;font-weight:700;}
.bc-brand h1{font-size:24px;line-height:32px;font-weight:700;color:var(--bc-text-primary);margin:0;}
.bc-brand p{font-size:14px;line-height:22px;font-weight:400;color:var(--bc-text-secondary);margin:2px 0 0;}
.bc-panel-title{font-size:20px;line-height:28px;font-weight:600;color:var(--bc-text-primary);margin:0 0 4px;}
.bc-tool-title{font-size:16px;line-height:24px;font-weight:500;color:var(--bc-text-primary);margin:0 0 8px;}
.bc-cap{font-size:12px;line-height:18px;font-weight:400;color:var(--bc-text-secondary);margin:0;}
.bc-mobile-hint{display:none;}
.bc-empty{padding:40px 16px;text-align:center;border:1px dashed var(--bc-border-strong);
  border-radius:10px;background:var(--bc-bg-surface);}
.bc-empty p{font-size:16px;line-height:24px;font-weight:500;color:var(--bc-text-primary);margin:0 0 6px;}
.bc-empty span{font-size:14px;line-height:22px;font-weight:400;color:var(--bc-text-secondary);}
[data-testid="stElementContainer"]:has(.bc-marker),
.element-container:has(.bc-marker){
  display:none !important; margin:0 !important; padding:0 !important; height:0 !important;
}
[data-testid="stButton"] button[kind="primary"],
[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stButton"] button[kind="primary"]:active{
  background-color:var(--bc-accent);color:var(--bc-text-on-accent);
  border-color:var(--bc-border-strong);}
[data-testid="stButton"] button[kind="primary"]:hover{background-color:var(--bc-accent-hover);}
[data-testid="stButton"] button[kind="primary"]:active{background-color:var(--bc-accent-active);}
[data-testid="stDownloadButton"] button{
  background-color:var(--bc-accent);color:var(--bc-text-on-accent);
  border-color:var(--bc-border-strong);}

/* 窄屏：三栏改单列。已上传时顺序为 预览 → 调节 → 更换照片。 */
@media (max-width: 768px){
  [data-testid="stHorizontalBlock"]{
    flex-direction:column !important; flex-wrap:nowrap !important; gap:0.5rem !important;
  }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]{
    width:100% !important; flex:1 1 auto !important; min-width:0 !important;
  }
  [data-testid="stHorizontalBlock"]:has(.bc-stage) > [data-testid="stColumn"]:nth-child(1){ order:3; }
  [data-testid="stHorizontalBlock"]:has(.bc-stage) > [data-testid="stColumn"]:nth-child(2){
    order:1; position:sticky; top:3.5rem; z-index:20;
    background:var(--bc-bg-base); padding-bottom:8px;
  }
  [data-testid="stHorizontalBlock"]:has(.bc-stage) > [data-testid="stColumn"]:nth-child(3){ order:2; }
  [data-testid="stHorizontalBlock"]:has(.bc-canvas-msg) > [data-testid="stColumn"]:nth-child(1){ order:2; }
  [data-testid="stHorizontalBlock"]:has(.bc-canvas-msg) > [data-testid="stColumn"]:nth-child(2){ order:1; }
  [data-testid="stHorizontalBlock"]:has(.bc-canvas-msg) > [data-testid="stColumn"]:nth-child(3){ order:3; }
  [data-testid="stHorizontalBlock"]:has(.bc-empty) > [data-testid="stColumn"]:nth-child(2),
  [data-testid="stHorizontalBlock"]:has(.bc-empty) > [data-testid="stColumn"]:nth-child(3){
    display:none !important;
  }
  [data-testid="stHorizontalBlock"]:has(.bc-stage) iframe,
  [data-testid="stHorizontalBlock"]:has(.bc-stage) [data-testid="stCustomComponentV1"]{
    height:56dvh !important; max-height:56dvh !important;
  }
  .bc-brand{ gap:8px; padding-bottom:8px; margin-bottom:8px; }
  .bc-brand h1{ font-size:20px; line-height:28px; }
  .bc-brand p{ display:none; }
  .bc-logo{ width:38px; height:38px; flex-basis:38px; font-size:20px; border-radius:8px; }
  .bc-mobile-hint{display:block;font-size:14px;line-height:22px;font-weight:400;
    color:var(--bc-text-secondary);margin:8px 0 0;}
  [data-testid="stColumn"]:has(.bc-has-photo) .bc-mobile-hint{ display:none !important; }
  .block-container{
    padding-top:0.6rem !important;
    padding-left:0.8rem !important;
    padding-right:0.8rem !important;
    padding-bottom:calc(16px + env(safe-area-inset-bottom)) !important;
  }
  [data-testid="stDownloadButton"] button{ min-height:44px; }
  [data-testid="stColumn"]:not(:has(.bc-has-photo)) [data-testid="stFileUploaderDropzone"]{
    background:transparent !important; border:none !important; padding:0 !important; min-height:0 !important;
  }
  [data-testid="stFileUploaderDropzoneInstructions"]{ display:none !important; }
  [data-testid="stColumn"]:not(:has(.bc-has-photo)) [data-testid="stFileUploaderDropzone"] button{
    font-size:0 !important; line-height:0 !important; min-height:44px; width:100%;
    background:var(--bc-accent) !important; color:var(--bc-text-on-accent) !important;
    border:1px solid var(--bc-border-strong) !important; border-radius:6px !important;
  }
  [data-testid="stColumn"]:not(:has(.bc-has-photo)) [data-testid="stFileUploaderDropzone"] button::after{
    content:"选择照片"; font-size:16px; line-height:24px; font-weight:500;
  }
  [data-testid="stColumn"]:not(:has(.bc-has-photo)) [data-testid="stFileUploaderDropzone"] button:hover{
    background:var(--bc-accent-hover) !important;
  }
  [data-testid="stColumn"]:not(:has(.bc-has-photo)) [data-testid="stFileUploaderDropzone"] button:active{
    background:var(--bc-accent-active) !important;
  }
  [data-testid="stColumn"]:not(:has(.bc-has-photo)) [data-testid="stFileUploaderDropzone"] button svg,
  [data-testid="stColumn"]:not(:has(.bc-has-photo)) [data-testid="stFileUploaderDropzone"] button [data-testid="stIconMaterial"]{
    display:none !important;
  }
  [data-testid="stColumn"]:has(.bc-has-photo) [data-testid="stFileUploader"] [data-testid="stWidgetLabel"]{
    display:none !important;
  }
  [data-testid="stColumn"]:has(.bc-has-photo) [data-testid="stFileUploaderDropzone"]{
    position:relative; min-height:44px; height:44px; padding:0 !important;
    display:flex; align-items:center; justify-content:center; overflow:hidden;
    background:var(--bc-bg-surface) !important;
    border:1px solid var(--bc-border-strong) !important; border-radius:6px !important;
  }
  [data-testid="stColumn"]:has(.bc-has-photo) [data-testid="stFileUploaderDropzone"]::after{
    content:"更换照片"; font-size:16px; line-height:24px; font-weight:500;
    color:var(--bc-text-primary); pointer-events:none;
  }
  [data-testid="stColumn"]:has(.bc-has-photo) [data-testid="stFileUploaderDropzone"] > *:not([data-testid="stFileUploaderDropzoneInput"]){
    visibility:hidden !important; position:absolute !important; height:0 !important; overflow:hidden !important;
  }
  [data-testid="stColumn"]:has(.bc-has-photo) [data-testid="stFileUploaderDropzoneInput"]{
    opacity:0 !important; position:absolute !important; inset:0 !important;
    width:100% !important; height:100% !important; z-index:2 !important; cursor:pointer;
  }
  [data-testid="stColumn"]:has(.bc-has-photo) [data-testid="stFileUploaderFile"]{
    display:none !important;
  }
}
</style>
""",
        unsafe_allow_html=True,
    )


def _compare_frame_height(height: int, width: int) -> int:
    aspect_h = _PREVIEW_WIDTH * height / max(width, 1)
    image_h = min(_MAX_PREVIEW_H, max(160.0, aspect_h))
    return int(image_h + _COMPARE_CHROME)


def _compare_view(original_bgr: np.ndarray, result_bgr: np.ndarray) -> None:
    """等比例叠放原图与结果。点按按钮切换，不拦截页面滚动。

    窄屏下外层 CSS 把 iframe 限制在约 56dvh；组件内部用 object-fit: contain，
    不拉伸、不裁切。桌面使用按宽高比估算并封顶的像素高度。
    """
    def _data_uri(bgr: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            return ""
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    orig_uri = _data_uri(original_bgr)
    result_uri = _data_uri(result_bgr)
    height, width = result_bgr.shape[:2]
    frame_height = _compare_frame_height(height, width)
    component = """
<style>
:root{
  --bc-bg-base:#FAF7F4;
  --bc-bg-surface:#FFFFFF;
  --bc-text-primary:#2B2622;
  --bc-text-secondary:#6B6259;
  --bc-accent:#E8A598;
  --bc-accent-hover:#D98E80;
  --bc-accent-active:#C57A6C;
  --bc-text-on-accent:#2B2622;
  --bc-border-strong:#8A8178;
  --bc-focus:#0B2E59;
}
html,body{margin:0;height:100%;background:var(--bc-bg-base);overflow:hidden;}
.hc-wrap{
  box-sizing:border-box;height:100%;display:flex;flex-direction:column;
  font-family:system-ui,-apple-system,"PingFang SC",sans-serif;
}
.hc-btn{
  flex:0 0 auto;display:block;width:100%;box-sizing:border-box;
  min-height:44px;margin:0 0 8px;padding:8px 16px;
  font-size:16px;line-height:24px;font-weight:500;
  color:var(--bc-text-on-accent);background:var(--bc-accent);
  border:1px solid var(--bc-border-strong);border-radius:6px;
  cursor:pointer;touch-action:manipulation;
}
.hc-btn:hover{background:var(--bc-accent-hover);}
.hc-btn:active,.hc-btn[aria-pressed="true"]{background:var(--bc-accent-active);}
.hc-btn:focus-visible{outline:3px solid var(--bc-focus);outline-offset:2px;}
.hc-stage{
  position:relative;flex:1 1 auto;min-height:0;width:100%;
  touch-action:pan-y;user-select:none;-webkit-user-select:none;-webkit-touch-callout:none;
}
.hc-stage img{
  position:absolute;inset:0;width:100%;height:100%;
  object-fit:contain;object-position:center;
  border-radius:10px;pointer-events:none;
}
.hc-orig{visibility:hidden;}
.hc-wrap.hc-show-orig .hc-orig{visibility:visible;}
.hc-wrap.hc-show-orig .hc-result{visibility:hidden;}
.hc-badge{
  position:absolute;top:8px;left:8px;z-index:2;pointer-events:none;
  padding:2px 8px;border-radius:6px;background:var(--bc-bg-surface);
  color:var(--bc-text-primary);border:1px solid var(--bc-border-strong);
  font-size:12px;line-height:18px;font-weight:400;
}
.hc-tip{
  flex:0 0 auto;font-size:12px;line-height:18px;font-weight:400;
  color:var(--bc-text-secondary);margin:8px 0 0;text-align:center;
}
</style>
<div class="hc-wrap" id="hc_root">
  <button type="button" class="hc-btn" id="hc_btn" aria-pressed="false"
          aria-label="看原图">看原图</button>
  <div class="hc-stage" id="hc_stage">
    <img class="hc-result" id="hc_result" alt="美颜结果" src="__RESULT__">
    <img class="hc-orig" id="hc_orig" alt="原图" aria-hidden="true" src="__ORIG__">
    <span class="hc-badge" id="hc_badge" aria-live="polite">效果</span>
  </div>
  <p class="hc-tip">点按按钮，在原图和美颜效果之间切换</p>
</div>
<script>
(function(){
  var root=document.getElementById('hc_root');
  var btn=document.getElementById('hc_btn');
  var stage=document.getElementById('hc_stage');
  var badge=document.getElementById('hc_badge');
  var orig=document.getElementById('hc_orig');
  var result=document.getElementById('hc_result');
  var showingOrig=false;
  function apply(){
    root.classList.toggle('hc-show-orig', showingOrig);
    btn.setAttribute('aria-pressed', showingOrig ? 'true' : 'false');
    btn.textContent=showingOrig ? '看效果' : '看原图';
    btn.setAttribute('aria-label', showingOrig ? '看效果' : '看原图');
    badge.textContent=showingOrig ? '原图' : '效果';
    orig.setAttribute('aria-hidden', showingOrig ? 'false' : 'true');
    result.setAttribute('aria-hidden', showingOrig ? 'true' : 'false');
  }
  btn.addEventListener('click', function(){
    showingOrig=!showingOrig;
    apply();
  });
  function scrollParent(dy){
    try{
      var doc=window.parent.document;
      var nodes=doc.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main');
      for(var i=0;i<nodes.length;i++){
        var el=nodes[i];
        if(el.scrollHeight>el.clientHeight+1){
          el.scrollBy(0, dy);
          return;
        }
      }
      window.parent.scrollBy(0, dy);
    }catch(err){}
  }
  var lastY=0;
  stage.addEventListener('touchstart', function(e){
    if(e.touches.length===1) lastY=e.touches[0].clientY;
  }, {passive:true});
  stage.addEventListener('touchmove', function(e){
    if(e.touches.length!==1) return;
    var y=e.touches[0].clientY;
    scrollParent(lastY-y);
    lastY=y;
  }, {passive:true});
  stage.addEventListener('wheel', function(e){
    scrollParent(e.deltaY);
  }, {passive:true});
})();
</script>
"""
    component = component.replace("__RESULT__", result_uri).replace("__ORIG__", orig_uri)
    st_component_html(component, height=frame_height, scrolling=False)


def _marker(class_name: str) -> None:
    st.markdown(
        f'<div class="{class_name} bc-marker" hidden></div>',
        unsafe_allow_html=True,
    )


def _run_preview(image: np.ndarray, uploaded, params: tuple[float, float, float, float]):
    smooth_strength, exposure_gain, color_temp, skin_warmth = params
    file_key = hashlib.sha256(uploaded.getvalue()).hexdigest()
    cache_key = (file_key, params)
    cached = st.session_state.get("bc_result")
    if cached is not None and cached["key"] == cache_key:
        return cached["result"]

    pipeline_cfg, module_cfgs = _load_configs()
    module_cfgs = {k: dict(v) for k, v in module_cfgs.items()}
    module_cfgs["smooth"] = {**module_cfgs["smooth"], "strength": smooth_strength}
    # 磨皮滑块联动高频回注：0→1.1（细节最全），0.7→0.75（默认，基线内最强），
    # 1→0.7。低于 0.70 会越 PRD 高频保留下限，故不到 1 时取 0.7 兜底。
    hp = round(1.1 - 0.5 * smooth_strength, 3)
    module_cfgs["freq_enhance"] = {
        **module_cfgs["freq_enhance"],
        "highpass_gain": max(0.7, hp),
    }
    module_cfgs["exposure"] = {**module_cfgs["exposure"], "gain": exposure_gain}
    module_cfgs["color"] = {
        **module_cfgs["color"],
        "temperature": color_temp,
        "skin_balance_strength": skin_warmth,
    }
    with st.spinner("正在美颜…"):
        result = run_pipeline(image, pipeline_cfg, module_cfgs, mode="preview")
    st.session_state["bc_result"] = {"key": cache_key, "result": result}
    return result


def main() -> None:
    st.set_page_config(page_title="焕颜相机 BeautyCam", layout="wide")
    _inject_css()
    _consume_reset()

    st.markdown(
        '<div class="bc-brand">'
        '<div class="bc-logo">焕</div>'
        '<div><h1>焕颜相机 BeautyCam</h1>'
        '<p>上传照片，轻松美颜，效果实时可见</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    col_tool, col_canvas, col_param = st.columns([1.2, 3.0, 1.8], gap="medium")

    with col_tool:
        st.markdown('<p class="bc-tool-title">选择照片</p>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "选择照片",
            type=["jpg", "jpeg", "png", "bmp"],
            accept_multiple_files=False,
            label_visibility="collapsed",
            help="支持 JPG / PNG 等常见格式，最大 20MB。",
        )
        if uploaded is not None:
            _marker("bc-has-photo")
            st.markdown(
                f'<p class="bc-cap">{uploaded.name} · {uploaded.size / 1024:.0f} KB</p>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<p class="bc-mobile-hint">上传后可调节磨皮、亮度、肤色，实时查看效果</p>',
            unsafe_allow_html=True,
        )

    with col_param:
        st.markdown('<p class="bc-panel-title">美颜调节</p>', unsafe_allow_html=True)
        disabled = uploaded is None
        smooth_strength = st.slider(
            "磨皮", 0.0, 1.0, _SLIDER_DEFAULTS["bc_smooth"], 0.05,
            key="bc_smooth", disabled=disabled,
            help="数值越大，皮肤越光滑细腻。")
        exposure_gain = st.slider(
            "亮度", 0.0, 1.0, _SLIDER_DEFAULTS["bc_exposure"], 0.05,
            key="bc_exposure", disabled=disabled,
            help="数值越大，照片越明亮；建议保持默认，避免过亮。")
        color_temp = st.slider(
            "冷暖", -1.0, 1.0, _SLIDER_DEFAULTS["bc_color_temp"], 0.1,
            key="bc_color_temp", disabled=disabled,
            help="向左偏冷，向右偏暖。")
        skin_warmth = st.slider(
            "红润", 0.0, 1.0, _SLIDER_DEFAULTS["bc_skin_warmth"], 0.05,
            key="bc_skin_warmth", disabled=disabled,
            help="数值越大，肤色越红润自然；脸色偏白可调大。")
        if st.button("恢复默认", disabled=disabled, use_container_width=True):
            st.session_state["bc_reset"] = True
            st.rerun()
        st.divider()
        st.markdown(
            '<p class="bc-cap">调节后效果实时更新，满意即可保存。</p>',
            unsafe_allow_html=True,
        )

    with col_canvas:
        if uploaded is None:
            st.markdown(
                '<div class="bc-empty"><p>请先上传一张人像照片</p>'
                '<span>上传后可调节磨皮、亮度、肤色，实时查看效果</span></div>',
                unsafe_allow_html=True,
            )
            return

        if uploaded.size > _MAX_UPLOAD_MB * 1024 * 1024:
            _marker("bc-canvas-msg")
            st.error(
                f"图片过大（{uploaded.size / 1024 / 1024:.1f}MB），"
                f"请上传不超过 {_MAX_UPLOAD_MB}MB 的照片。"
            )
            return

        image = _decode(uploaded)
        if image is None:
            _marker("bc-canvas-msg")
            st.error("无法识别这张照片，请换一张 JPG / PNG 图片试试。")
            return

        result = _run_preview(
            image,
            uploaded,
            (smooth_strength, exposure_gain, color_temp, skin_warmth),
        )
        if result is None or not result.succeeded:
            _marker("bc-canvas-msg")
            st.error("处理未成功，请换一张照片再试。")
            return
        if result.final_bgr is None:
            _marker("bc-canvas-msg")
            st.error("处理未成功，请换一张照片再试。")
            return

        _marker("bc-stage")
        _compare_view(image, result.final_bgr)
        ok, buf = cv2.imencode(".png", result.final_bgr)
        if ok:
            st.download_button(
                "保存美颜照片",
                data=io.BytesIO(buf.tobytes()),
                file_name="beautycam_result.png",
                mime="image/png",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
