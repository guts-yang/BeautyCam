#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成焕颜相机 3 分钟答辩 PPT。

输出 docs/presentation/BeautyCam-3min.pptx。
演示页左侧留 16:9 播放框，放映前把 MP4 插入并盖住这个框。
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_FILL
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
PRESENTATION = ROOT / "docs" / "presentation"
OUT_PATH = PRESENTATION / "BeautyCam-3min.pptx"
BACKGROUND = {
    1: PRESENTATION / "background-4.png",
    2: PRESENTATION / "background-2.png",
    3: PRESENTATION / "background-1.png",
    4: PRESENTATION / "background-3.png",
    5: PRESENTATION / "background-2.png",
    6: PRESENTATION / "background-2.png",
    7: PRESENTATION / "background-2.png",
    8: PRESENTATION / "background-2.png",
    9: PRESENTATION / "background-3.png",
    10: PRESENTATION / "background-2.png",
    11: PRESENTATION / "background-4.png",
}

SLIDE_W = 12192000
SLIDE_H = 6858000
FONT = "微软雅黑"
FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
LINE_FACTOR = 1.30

INK = "3F3330"
ROSE = "9C5648"
LINE = "E4A898"
MUTED = "8C746C"
DIM = "A8928A"
CARD = "FFFFFF"
TOTAL_SLIDES = 11
_COVERS: dict[Path, io.BytesIO] = {}

# 口播按 STAR 叙事分配，合计由 SPOKEN_SECONDS 汇总，控制在 3 分钟内。
# 第 1、3 页是 Situation，第 2、4 页是 Task，第 5—8 页是 Action，
# 第 9—11 页是 Result。
NOTES = {
    1: (
        10,
        [
            "S：老师好，我们做的是焕颜相机。",
            "常见美颜为了让皮肤变平，常常把眉眼、轮廓和肤色一起处理。",
            "我们的定位只有一句话：只动该动的皮肤，边缘和暖色留下来。",
        ],
        [],
    ),
    2: (
        26,
        [
            "T：先说清楚我们要完成什么，以及谁负责什么。",
            "廖晨扬 lcy 统筹分工，负责产品架构、GitHub 工作流、Streamlit 前端部署，以及 PPT 和答辩。",
            "罗皓天 lht 负责自适应肤色检测、图割分割、曝光增强、保边磨皮、频域细节，并完成算法测试与调优。",
            "刘诗琪 lsq 负责运动模糊复原、色彩增强、白平衡、质量评价、模块测试和实验结果可视化。",
        ],
        [],
    ),
    3: (
        20,
        [
            "S：这个痛点具体表现为三件事。",
            "第一，磨皮如果不分区域，眉眼唇会一起变糊；第二，强度越大不代表效果越好；第三，白平衡过强会把自然暖色拉灰。",
            "所以我们把目标定成：只磨皮肤，强度有上限，肤色不拉灰。",
        ],
        [
            "答辩口径：主指标是掩码 IoU、方差下降是否落在 20% 到 40%、边缘保持 EPI。PSNR 和 SSIM 会随模糊升高，不作为磨皮成绩。",
        ],
    ),
    4: (
        16,
        [
            "T：七项课程要求，最后收成一条可运行的传统图像处理流水线。",
            "顺序是复原、肤色、曝光、平滑、频域、色彩，再用指标评价。",
            "清晰照片默认不复原，全程不训练深度学习模型；验收看的是能运行、效果自然、参数可调、结果可评价。",
        ],
        [
            "答辩口径：执行顺序是复原、肤色、曝光、平滑、频域、色彩，不是题目列举顺序。复原在第 8 页说明，清晰照片默认关闭。",
        ],
    ),
    5: (
        18,
        [
            "A：桌面上点按看原图，再点回看效果。",
            "技术关键是先圈准：YCrCb 找候选，Haar 定人脸，GrabCut 切开，眉眼唇主动让开，鼻子仍留在皮肤里。",
            "四十张开发校准样本上，IoU 是 0.75，召回是 0.90。",
        ],
        [
            "视频 1：B_desktop_compare.mp4。桌面宽屏上传正脸，点按一次看原图，再点回看效果。角标要能看出效果和原图。H.264、无声、1920×1080、6 到 10 秒。在这个 16:9 框内插入 B_desktop_compare.mp4。",
            "答辩口径：精确值是 IoU 0.753、召回 0.904。Haar 是 OpenCV 自带的传统级联，不是深度学习，但属于预训练分类器，不能说成零预训练。这 40 张参与过开发校准，没有独立留出集，不要讲成泛化测试。",
        ],
    ),
    6: (
        18,
        [
            "A：同一张照片，依次调磨皮、亮度、冷暖和红润。",
            "双边滤波先平滑，高频只回注约 1.1 倍，把细节送回来；磨皮强度控制在 20% 到 40%。",
            "结果是方差下降 26%，边缘保持 0.999，不追求越糊越高的 PSNR。",
        ],
        [
            "视频 2：B_desktop_sliders.mp4。同一张照片依次轻推磨皮、亮度、冷暖、红润，每次停约 1 秒。不要拆成四段。在这个 16:9 框内插入 B_desktop_sliders.mp4。第 7 页再插入同一段，换页后不会接着播。",
            "答辩口径：方差下降宏平均是 25.9%。边缘保持精确值：空间域 0.9987，频域 0.9995。幻灯片记成 0.999。",
        ],
    ),
    7: (
        16,
        [
            "A：亮度用 CLAHE 和自适应伽马，过曝像素压到 0。",
            "冷暖主要改背景，红润只管皮肤：背景强度 0.6，皮肤 0.3。",
            "饱和度只补 5%。",
            "这样既改善光线，也不把脸上的暖色洗掉。",
        ],
        [
            "在这个 16:9 框内插入 B_desktop_sliders.mp4，与第 6 页同一段。",
            "答辩口径：欠曝提亮约 21% 只来自本批唯一一张平均亮度低于 90 的图。被问到就说明样本量。幻灯片不写这个百分比。过曝像素为 0，指的是这张图输出里亮度大于 250 的比例。",
        ],
    ),
    8: (
        12,
        [
            "A：清晰照片默认不复原，避免无故产生振铃。",
            "手机端也能操作，预览在上，调节在下；同一套参数逻辑从桌面端延伸到移动端。",
        ],
        [
            "视频 3：C_mobile_case.mp4。浏览器设备模式选 iPhone 14 Pro，手机页面居中导出 1920×1080，左右留空。必须看见预览在上、调节在下，并点按一次原图和效果。在这个 16:9 框内插入 C_mobile_case.mp4。",
            "答辩口径：界面没有复原开关。当前实现不自动估计模糊核。长度 15、角度 0 来自 config/restore.yaml。不要讲倒谱或霍夫变换。",
        ],
    ),
    9: (
        16,
        [
            "R：这些数，用来核对刚才的差异。",
            "IoU 和召回看圈得准不准，方差看磨得平不平，EPI 看边缘还在不在。",
            "固定四十张、同一配置、可复现；主观看脸，客观只看平滑、边缘和偏色。",
        ],
        [
            "答辩口径：高频保留精确值 1.069，要求区间是 0.70 到 1.30。不要用 PSNR 或 SSIM 评价磨皮，越糊这两个数越高。40 张没有独立留出集。",
        ],
    ),
    10: (
        14,
        [
            "R：结果不只是一次 Demo。",
            "任务记在 Issues，改动用 Pull Request 合入 main。",
            "合入前，3.10 和 3.12 都跑单元测试和端到端测试。",
            "课程网页由 GitHub Pages 自动发布。",
        ],
        [],
    ),
    11: (
        12,
        [
            "R：架构上，七个模块互不调用，顺序、开关、参数全部配置化。",
            "焕颜相机的结果可以浓缩成三句话：",
            "磨得干净。边缘还在。肤色还是你的。",
            "谢谢。",
        ],
        [],
    ),
}
SPOKEN_SECONDS = sum(item[0] for item in NOTES.values())


def emu(inches: float) -> int:
    return int(Inches(inches))


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def font_file(bold: bool) -> ImageFont.FreeTypeFont | Path:
    return FONT_BOLD if bold else FONT_REGULAR


def load_font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_file(bold)), size=size)


def text_width(text: str, size: int, bold: bool) -> float:
    if text == "":
        return 0.0
    return load_font(size, bold).getlength(text) / 72.0 * 1.04


def wrap_text(text: str, size: int, bold: bool, width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if paragraph == "":
            lines.append("")
            continue
        current = ""
        for char in paragraph:
            trial = current + char
            if current and text_width(trial, size, bold) > width:
                lines.append(current)
                current = char
            else:
                current = trial
        lines.append(current)
    return lines


def set_run_font(run, size: int, color: str, bold: bool) -> None:
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    run.font.italic = False
    props = run._r.get_or_add_rPr()
    for tag in ("latin", "ea", "cs"):
        node = props.find(qn(f"a:{tag}"))
        if node is None:
            node = etree.SubElement(props, qn(f"a:{tag}"))
        node.set("typeface", FONT)


def set_text_frame(shape, paragraphs: list[tuple[str, int, str, bool]],
                   align, anchor: str) -> None:
    frame = shape.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.04)
    frame.margin_top = Inches(0.02)
    frame.margin_bottom = Inches(0.02)
    body = frame._txBody.bodyPr
    body.set("anchor", anchor)
    for child in list(body):
        if child.tag.endswith("Fit"):
            body.remove(child)
    body.append(etree.SubElement(body, qn("a:noAutofit")))

    for index, (text, size, color, bold) in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = Pt(size * LINE_FACTOR)
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(0)
        run = paragraph.add_run()
        run.text = text
        set_run_font(run, size, color, bold)


def fill_shape(shape, color: str) -> None:
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)


def hide_line(shape) -> None:
    shape.line.fill.background()


def add_rect(slide, x, y, w, h, fill: str, name: str):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    fill_shape(shape, fill)
    hide_line(shape)
    shape.name = name
    return shape


def add_round(slide, x, y, w, h, fill: str, name: str, radius: float = 0.15):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    fill_shape(shape, fill)
    shape.line.color.rgb = rgb(LINE)
    shape.line.width = Pt(1.25)
    shape.adjustments[0] = radius
    shape.name = name
    return shape


def add_text(slide, text, x, y, w, h, size, color, bold=False,
             align=PP_ALIGN.LEFT, anchor="t", name="copy"):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    box.name = name
    set_text_frame(box, [(text, size, color, bold)], align, anchor)
    return box


def add_lines(slide, lines, x, y, w, h, align=PP_ALIGN.LEFT, anchor="t", name="copy"):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    box.name = name
    set_text_frame(box, lines, align, anchor)
    return box


def cover_fit(path: Path) -> io.BytesIO:
    """居中裁成 16:9，避免铺满时把波纹拉变形。"""
    cached = _COVERS.get(path)
    if cached is None:
        with Image.open(path) as image:
            photo = image.convert("RGB")
        width, height = photo.size
        target = 16 / 9
        current = width / height
        if current > target + 0.002:
            new_width = int(round(height * target))
            left = (width - new_width) // 2
            photo = photo.crop((left, 0, left + new_width, height))
        elif current < target - 0.002:
            new_height = int(round(width / target))
            top = (height - new_height) // 2
            photo = photo.crop((0, top, width, top + new_height))
        photo = photo.resize((1920, 1080), Image.Resampling.LANCZOS)
        cached = io.BytesIO()
        photo.save(cached, format="PNG")
        _COVERS[path] = cached
    cached.seek(0)
    return cached


def paint_background(slide, image_path: Path) -> None:
    _, relation_id = slide.part.get_or_add_image_part(cover_fit(image_path))
    background = slide._element.cSld.get_or_add_bgPr()
    blip_fill = background.get_or_change_to_blipFill()
    for child in list(blip_fill):
        blip_fill.remove(child)
    blip = etree.SubElement(blip_fill, qn("a:blip"))
    blip.set(qn("r:embed"), relation_id)
    stretch = etree.SubElement(blip_fill, qn("a:stretch"))
    etree.SubElement(stretch, qn("a:fillRect"))


def add_notes(slide, page: int) -> None:
    seconds, spoken, extra = NOTES[page]
    lines = [f"【{seconds}秒】", *spoken]
    if extra:
        lines.append("以下不口播。")
        lines.extend(extra)
    frame = slide.notes_slide.notes_text_frame
    frame.text = lines[0]
    for line in lines[1:]:
        frame.add_paragraph().text = line


def add_chrome(slide, page: int) -> None:
    add_text(slide, "焕颜相机", 0.50, 0.24, 3.4, 0.36,
             13, ROSE, True, anchor="ctr", name="chrome")
    add_text(slide, f"{page:02d}  /  {TOTAL_SLIDES}", 10.15, 0.24, 2.68, 0.36,
             13, DIM, False, PP_ALIGN.RIGHT, "ctr", name="chrome")


def new_slide(prs: Presentation, page: int, chrome: bool = True):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_background(slide, BACKGROUND[page])
    add_notes(slide, page)
    if chrome:
        add_chrome(slide, page)
    return slide


def add_video_well(slide, x, y, width, height, label: str, filename: str,
                   caption: str) -> float:
    """16:9 圆角白框。放映前把同名 MP4 插入并盖住这个框。"""
    add_round(slide, x, y, width, height, CARD, "slot", 0.06)
    add_text(slide, label, x + 0.16, y + height / 2 - 0.58, width - 0.32, 0.56,
             26, ROSE, True, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, filename, x + 0.16, y + height / 2 + 0.06, width - 0.32, 0.36,
             14, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, caption, x, y + height + 0.08, width, 0.36,
             13, ROSE, False, PP_ALIGN.LEFT, "ctr", name="caption")
    return height + 0.47


def fit_single_size(texts: list[str], width: float, size: int, bold: bool) -> int:
    usable = width - 0.08
    while size > 18 and any(text_width(text, size, bold) > usable for text in texts):
        size -= 1
    return size


def build_cover(prs: Presentation) -> None:
    slide = new_slide(prs, 1, chrome=False)
    add_text(slide, "BEAUTYCAM", 0.8, 1.38, 11.73, 0.38,
             14, ROSE, True, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, "焕颜相机", 0.8, 2.05, 11.73, 1.55,
             80, INK, True, PP_ALIGN.CENTER, "ctr", name="single")
    add_rect(slide, 6.05, 3.78, 1.23, 0.045, ROSE, "decor")
    add_text(slide, "只动该动的皮肤。", 0.8, 4.08, 11.73, 0.72,
             30, INK, False, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, "人脸美颜相机——肤色保护与细节增强", 0.8, 5.15, 11.73, 0.46,
             16, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")


def build_three(prs: Presentation, page: int, kicker: str,
                phrases: list[str], captions: list[str]) -> None:
    slide = new_slide(prs, page)
    add_text(slide, kicker, 0.8, 0.82, 11.73, 0.46,
             18, ROSE, True, PP_ALIGN.CENTER, "ctr", name="single")
    left = 0.72
    gap = 0.28
    width = (13.333 - left * 2 - gap * 2) / 3
    size = fit_single_size(phrases, width, 44, True)
    for index, phrase in enumerate(phrases):
        x = left + index * (width + gap)
        add_text(slide, f"{index + 1:02d}", x, 1.55, width, 0.40,
                 16, ROSE, True, PP_ALIGN.CENTER, "ctr", name="single")
        add_text(slide, phrase, x, 2.05, width, 1.05,
                 size, INK, True, PP_ALIGN.CENTER, "ctr", name="single")
        add_rect(slide, x + width / 2 - 0.28, 3.22, 0.56, 0.035, ROSE, "decor")
        add_text(slide, captions[index], x + 0.06, 3.36, width - 0.12, 0.46,
                 14, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")


def build_pipeline(prs: Presentation) -> None:
    slide = new_slide(prs, 4)
    add_text(slide, "T｜七项要求，一条流水线", 0.62, 1.45, 12.10, 0.78,
             36, INK, True, PP_ALIGN.CENTER, "ctr", name="single")
    labels = ["M5 复原", "M1 皮肤", "M2 提亮", "M3 磨皮",
              "M4 细节", "M6 色彩", "M7 评价"]
    left = 0.58
    right_margin = 0.58
    arrow_w = 0.19
    arrow_gap = 0.14
    usable = 13.333 - left - right_margin
    node_w = (usable - 6 * (arrow_w + arrow_gap)) / 7
    node_h = 1.42
    y = 3.18
    size = fit_single_size(labels, node_w, 16, True)
    for index, label in enumerate(labels):
        x = left + index * (node_w + arrow_w + arrow_gap)
        add_round(slide, x, y, node_w, node_h, CARD, "decor", 0.18)
        if index == 0:
            add_lines(
                slide,
                [(label, size, INK, True), ("默认关", 12, ROSE, False)],
                x + 0.04, y + 0.24, node_w - 0.08, node_h - 0.40,
                PP_ALIGN.CENTER, "ctr", "copy")
        else:
            add_text(slide, label, x + 0.04, y, node_w - 0.08, node_h,
                     size, INK, True, PP_ALIGN.CENTER, "ctr", name="single")
        if index < len(labels) - 1:
            arrow_x = x + node_w + arrow_gap / 2
            arrow_y = y + node_h / 2 - 0.055
            arrow = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, emu(arrow_x), emu(arrow_y), emu(arrow_w), emu(0.11))
            fill_shape(arrow, ROSE)
            hide_line(arrow)
            arrow.name = "decor"
    add_text(slide, "顺序是复原、肤色、曝光、平滑、频域、色彩。", 0.8, 5.05, 11.73, 0.42,
             15, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, "全程传统方法，不训练深度学习模型", 0.8, 5.52, 11.73, 0.42,
             15, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")


def feature_slots(count: int) -> tuple[float, float, float, float, float]:
    """返回 16:9 画面的 x、y、宽、高，以及多格之间的间距。"""
    if count == 1:
        picture_w = 6.96
        picture_h = picture_w * 9 / 16
        outer_h = picture_h + 0.47
        y = 0.78 + (6.28 - outer_h) / 2
        return 0.46, y, picture_w, picture_h, 0.0
    gap = 0.12
    span = 6.32
    picture_h = (span - gap - 0.47 * 2) / 2
    picture_w = picture_h * 16 / 9
    return 0.46, 0.76, picture_w, picture_h, gap


def text_block_height(body: str | None, metrics: list[tuple[str, str]],
                      footnote: str | None) -> float:
    height = 0.36 + 0.08 + 0.78 + 0.16
    if body:
        height += len(body.split("\n")) * 15 * LINE_FACTOR / 72 + 0.18
    else:
        height += 0.12
    height += 1.34 * len(metrics)
    if footnote:
        height += 0.38
    return height


def build_feature(prs: Presentation, page: int, kicker: str, title: str,
                  body: str | None, metrics: list[tuple[str, str]],
                  footnote: str | None, slots: list[tuple[str, str, str]]) -> None:
    slide = new_slide(prs, page)
    slot_x, slot_y, picture_w, picture_h, gap = feature_slots(len(slots))
    outer_h = picture_h + 0.47
    for index, (label, filename, caption) in enumerate(slots):
        add_video_well(
            slide, slot_x, slot_y + index * (outer_h + gap),
            picture_w, picture_h, label, filename, caption)

    text_x = slot_x + picture_w + 0.42
    text_w = 13.333 - text_x - 0.46
    block_h = text_block_height(body, metrics, footnote)
    slots_h = len(slots) * outer_h + max(len(slots) - 1, 0) * gap
    cursor = max(0.98, slot_y + (slots_h - block_h) / 2)
    add_text(slide, kicker, text_x, cursor, text_w, 0.36,
             14, ROSE, True, anchor="ctr", name="single")
    cursor += 0.44
    add_text(slide, title, text_x, cursor, text_w, 0.78,
             34, INK, True, anchor="ctr", name="single")
    cursor += 0.94
    if body:
        parts = body.split("\n")
        body_h = len(parts) * 15 * LINE_FACTOR / 72 + 0.08
        add_lines(
            slide, [(part, 15, MUTED, False) for part in parts],
            text_x, cursor, text_w, body_h, PP_ALIGN.LEFT, "t", "copy")
        cursor += body_h + 0.10
    else:
        cursor += 0.12
    for value, label in metrics:
        add_text(slide, value, text_x, cursor, text_w, 0.82,
                 40, ROSE, True, anchor="ctr", name="single")
        add_text(slide, label, text_x, cursor + 0.84, text_w, 0.34,
                 14, MUTED, False, anchor="ctr", name="single")
        cursor += 1.34
    if footnote:
        add_text(slide, footnote, text_x, cursor, text_w, 0.38,
                 13, DIM, False, anchor="ctr", name="single")
        cursor += 0.38
    if cursor > 7.15:
        raise RuntimeError(f"第 {page} 页右侧内容超出安全区：{cursor:.2f} 英寸")


def build_score(prs: Presentation) -> None:
    slide = new_slide(prs, 9)
    add_text(slide, "R｜这些数，用来核对差异。", 0.7, 0.95, 11.93, 0.78,
             36, INK, True, PP_ALIGN.CENTER, "ctr", name="single")
    metrics = [
        ("0.75", "IoU"),
        ("0.90", "召回"),
        ("26%", "方差下降"),
        ("0.999", "EPI"),
        ("1.07", "高频保留"),
    ]
    left = 0.48
    gap = 0.16
    width = (13.333 - left * 2 - gap * 4) / 5
    size = fit_single_size([item[0] for item in metrics], width, 44, True)
    for index, (value, label) in enumerate(metrics):
        x = left + index * (width + gap)
        add_text(slide, value, x, 2.55, width, 1.05,
                 size, ROSE, True, PP_ALIGN.CENTER, "ctr", name="single")
        add_text(slide, label, x, 3.68, width, 0.42,
                 15, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")
        add_rect(slide, x + width / 2 - 0.22, 4.22, 0.44, 0.03, ROSE, "decor")
    add_text(slide, "固定 40 张，同一配置，可复现。", 0.8, 5.35, 11.73, 0.46,
             18, INK, False, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, "IoU 和召回看圈得准不准，方差看磨得平不平，EPI 看边缘还在不在。",
             0.7, 4.55, 11.93, 0.46, 14, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, "主观看脸，客观只看平滑、边缘和偏色。", 0.8, 5.95, 11.73, 0.46,
             16, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")


def build_team(prs: Presentation) -> None:
    slide = new_slide(prs, 2)
    add_text(slide, "T｜分工先说清楚", 0.62, 1.35, 12.10, 0.72,
             36, INK, True, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, "产品与工程、检测增强、复原与评价。", 0.8, 2.12, 11.73, 0.36,
             16, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")

    members = [
        ("A  廖晨扬", "guts-yang  ·  lcy",
         ["统筹分工", "产品架构设计", "GitHub 工作流", "Streamlit 前端部署", "PPT 统筹与答辩"]),
        ("B  罗皓天", "qixing1227  ·  lht",
         ["自适应肤色检测", "图割分割优化", "自适应曝光增强", "空间域保边磨皮", "频域细节增强", "算法测试与调优"]),
        ("C  刘诗琪", "Shiqi0502  ·  lsq",
         ["运动模糊复原", "图像色彩增强", "白平衡校正", "图像质量评价", "模块测试与验证", "实验结果可视化"]),
    ]
    left = 0.58
    gap = 0.20
    card_w = (13.333 - left * 2 - gap * 2) / 3
    card_y = 2.58
    card_h = 2.96
    for index, (name, account, duties) in enumerate(members):
        x = left + index * (card_w + gap)
        add_round(slide, x, card_y, card_w, card_h, CARD, "decor", 0.12)
        add_text(slide, name, x + 0.12, card_y + 0.10, card_w - 0.24, 0.46,
                 22, ROSE, True, PP_ALIGN.CENTER, "ctr", name="single")
        add_text(slide, account, x + 0.12, card_y + 0.58, card_w - 0.24, 0.32,
                 13, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")
        add_lines(
            slide,
            [(duty, 13, INK, False) for duty in duties],
            x + 0.12, card_y + 0.96, card_w - 0.24, 1.84,
            PP_ALIGN.CENTER, "ctr", "copy")
    add_text(slide, "lcy 统筹 GitHub 工作流，任务经 Pull Request 合入 main。", 0.8, 5.68, 11.73, 0.36,
             14, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")


def build_engineering(prs: Presentation) -> None:
    slide = new_slide(prs, 10)
    add_text(slide, "R｜工程套件：结果可以交付", 0.62, 1.55, 12.10, 0.78,
             40, INK, True, PP_ALIGN.CENTER, "ctr", name="single")
    add_text(slide, "任务、合入、验证、发布，都留在仓库里。", 0.8, 2.45, 11.73, 0.42,
             16, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")
    tools = ["GitHub Pages", "Issues", "Pull Request", "测试流水线"]
    tool_gap = 0.22
    tool_w = (12.10 - tool_gap * 3) / 4
    for index, tool in enumerate(tools):
        x = 0.62 + index * (tool_w + tool_gap)
        add_round(slide, x, 3.55, tool_w, 1.15, CARD, "decor", 0.12)
        add_text(slide, tool, x + 0.08, 3.55, tool_w - 0.16, 1.15,
                 16, INK, True, PP_ALIGN.CENTER, "ctr", name="single")


def build_close(prs: Presentation) -> None:
    slide = new_slide(prs, 11, chrome=False)
    add_text(slide, "七个模块互不调用，开关和参数全部配置化。",
             0.8, 1.05, 11.73, 0.46, 18, MUTED, False, PP_ALIGN.CENTER, "ctr", name="single")
    add_rect(slide, 6.05, 1.68, 1.23, 0.045, ROSE, "decor")
    lines = [
        ("磨得干净。", INK),
        ("边缘还在。", INK),
        ("肤色还是你的。", ROSE),
    ]
    y = 1.95
    for text, color in lines:
        add_text(slide, text, 0.8, y, 11.73, 0.92,
                 44, color, True, PP_ALIGN.CENTER, "ctr", name="single")
        y += 0.92
    add_text(slide, "谢谢", 0.8, 4.85, 11.73, 0.40,
             16, DIM, False, PP_ALIGN.CENTER, "ctr", name="single")


def build() -> Presentation:
    missing = [path for path in dict.fromkeys(BACKGROUND.values()) if not path.is_file()]
    if missing:
        names = "、".join(str(path) for path in missing)
        raise FileNotFoundError(f"缺少背景图：{names}")
    if not FONT_REGULAR.is_file() or not FONT_BOLD.is_file():
        raise FileNotFoundError("未找到微软雅黑字体文件")

    prs = Presentation()
    prs.slide_width = Emu(SLIDE_W)
    prs.slide_height = Emu(SLIDE_H)
    prs.core_properties.title = "焕颜相机"
    prs.core_properties.subject = "人脸美颜相机——肤色保护与细节增强"
    prs.core_properties.author = "BeautyCam"
    prs.core_properties.category = "三分钟课程答辩"

    build_cover(prs)
    build_team(prs)
    build_three(
        prs, 3, "S｜差异有三处",
        ["只磨皮肤", "强度有上限", "肤色不拉灰"],
        ["眉眼唇主动让开", "方差落在 20%–40%", "皮肤校正弱于背景"])
    build_pipeline(prs)
    build_feature(
        prs, 5, "A｜先把处理范围圈准", "只动皮肤",
        "YCrCb 找候选，Haar 定人脸，\nGrabCut 切开，眉眼唇让开。\n鼻子仍留在皮肤里。",
        [("0.75", "IoU"), ("0.90", "召回")],
        None,
        [("视频 1", "B_desktop_compare.mp4",
          "视频 1 · 桌面宽屏：点按看原图，再点回看效果")])
    build_feature(
        prs, 6, "A｜空间域加上频率域", "磨皮但不糊",
        "双边滤波守住边缘，高频只回注 1.1 倍。\n先在空间域磨平，再把细节送回去。",
        [("26%", "方差下降"), ("0.999", "边缘保持")],
        "甜区 20%–40%",
        [("视频 2", "B_desktop_sliders.mp4",
          "视频 2 · 同一张照片，依次调节磨皮、亮度、冷暖、红润")])
    build_feature(
        prs, 7, "A｜光线和颜色分开处理", "提亮不爆，校色不灰",
        "CLAHE 与自适应伽马负责提亮。\n皮肤强度 0.3，背景按 0.6 校正。",
        [("0", "过曝像素"), ("0.3", "皮肤白平衡")],
        "饱和度只补 5%",
        [("视频 2", "B_desktop_sliders.mp4",
          "视频 2 · 同一段，本页继续放")])
    build_feature(
        prs, 8, "A｜清晰照片不做多余处理", "手机上同样能调",
        "线性 PSF + 维纳滤波，默认关闭。\n预览在上，调节在下。",
        [],
        None,
        [("视频 3", "C_mobile_case.mp4",
          "视频 3 · 手机窄屏：预览在上，点按切换原图")])
    build_score(prs)
    build_engineering(prs)
    build_close(prs)
    return prs


def shape_inches(shape) -> tuple[float, float, float, float]:
    return (
        shape.left / 914400,
        shape.top / 914400,
        shape.width / 914400,
        shape.height / 914400,
    )


def paragraphs_of(shape) -> list[tuple[str, int, bool]]:
    if not shape.has_text_frame:
        return []
    found = []
    for paragraph in shape.text_frame.paragraphs:
        texts = []
        size = None
        bold = False
        for run in paragraph.runs:
            texts.append(run.text or "")
            if run.font.size is not None:
                size = int(round(run.font.size.pt))
            bold = bool(run.font.bold)
        text = "".join(texts)
        if text and size is not None:
            found.append((text, size, bold))
    return found


def intersects(a, b) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (ax + aw > bx + 0.03 and bx + bw > ax + 0.03
            and ay + ah > by + 0.03 and by + bh > ay + 0.03)


def audit(prs: Presentation) -> list[str]:
    errors: list[str] = []
    if len(prs.slides) != TOTAL_SLIDES:
        errors.append(f"页数是 {len(prs.slides)}，应为 {TOTAL_SLIDES}")
    if abs(prs.slide_width - SLIDE_W) > 20 or abs(prs.slide_height - SLIDE_H) > 20:
        errors.append("幻灯片不是 16:9")

    total_seconds = 0
    slot_count = 0
    caption_count = 0
    slide_text: list[str] = []

    for page, slide in enumerate(prs.slides, start=1):
        notes = slide.notes_slide.notes_text_frame.text or ""
        matched = re.search(r"【(\d+)秒】", notes)
        if not matched:
            errors.append(f"第 {page} 页备注缺少秒数")
        else:
            total_seconds += int(matched.group(1))
        if page in NOTES and not all(line in notes for line in NOTES[page][1]):
            errors.append(f"第 {page} 页口播备注不完整")

        if slide.background.fill.type != MSO_FILL.PICTURE:
            errors.append(f"第 {page} 页背景不是图片")

        text_boxes = []
        for shape in slide.shapes:
            x, y, w, h = shape_inches(shape)
            if x < -0.02 or y < -0.02 or x + w > 13.36 or y + h > 7.53:
                errors.append(f"第 {page} 页形状越界：{shape.name}")
            if shape.name == "slot":
                slot_count += 1
                if abs(w / h - 16 / 9) > 0.04:
                    errors.append(f"第 {page} 页播放框不是 16:9")
            if shape.has_text_frame:
                content = "\n".join(item[0] for item in paragraphs_of(shape))
                slide_text.append(content)
                if content.startswith("视频") and shape.name == "caption":
                    caption_count += 1
                if shape.name in {"copy", "single", "caption", "chrome"}:
                    text_boxes.append((shape, (x, y, w, h)))
                    usable_w = max(w - 0.08, 0.2)
                    usable_h = max(h - 0.04, 0.1)
                    needed = 0.0
                    lines_used = 0
                    for text, size, bold in paragraphs_of(shape):
                        lines = wrap_text(text, size, bold, usable_w)
                        lines_used += len(lines)
                        needed += len(lines) * size * LINE_FACTOR / 72.0
                    if needed > usable_h + 0.02:
                        errors.append(
                            f"第 {page} 页文字溢出：{content[:24]} "
                            f"需要 {needed:.2f} 英寸，框高 {usable_h:.2f} 英寸")
                    if shape.name == "single" and lines_used != 1:
                        errors.append(f"第 {page} 页单行文字发生换行：{content}")

        for index, (left_shape, left_box) in enumerate(text_boxes):
            for right_shape, right_box in text_boxes[index + 1:]:
                if intersects(left_box, right_box):
                    errors.append(
                        f"第 {page} 页文字重叠："
                        f"{left_shape.name} / {right_shape.name}")

    if total_seconds != SPOKEN_SECONDS:
        errors.append(f"口播合计 {total_seconds} 秒，应为 {SPOKEN_SECONDS} 秒")
    if slot_count != 4:
        errors.append(f"播放框 {slot_count} 个，应为 4 个")
    if caption_count != 4:
        errors.append(f"视频说明 {caption_count} 条，应为 4 条")

    visible = "\n".join(slide_text)
    for banned in ("+21", "21%", "倒谱", "霍夫", "零预训练", "Hough"):
        if banned in visible:
            errors.append(f"幻灯片出现了不应展示的表述：{banned}")
    for required in ("焕颜相机", "只动该动的皮肤。", "分工先说清楚",
                     "廖晨扬", "罗皓天", "刘诗琪",
                     "统筹分工", "产品架构设计", "GitHub 工作流",
                     "Streamlit 前端部署", "PPT 统筹与答辩",
                     "自适应肤色检测", "图割分割优化", "自适应曝光增强",
                     "空间域保边磨皮", "频域细节增强", "算法测试与调优",
                     "运动模糊复原", "图像色彩增强", "白平衡校正",
                     "图像质量评价", "模块测试与验证", "实验结果可视化",
                     "只磨皮肤", "强度有上限", "肤色不拉灰", "眉眼唇主动让开",
                     "顺序是复原、肤色、曝光、平滑、频域、色彩。",
                     "只动皮肤", "鼻子仍留在皮肤里。", "磨皮但不糊",
                     "先在空间域磨平，再把细节送回去。",
                     "CLAHE 与自适应伽马负责提亮。", "0.75", "0.90", "26%", "0.999",
                     "1.07", "IoU 和召回看圈得准不准",
                     "工程套件", "GitHub Pages", "Issues",
                     "Pull Request", "测试流水线",
                     "磨得干净。", "边缘还在。", "肤色还是你的。"):
        if required not in visible:
            errors.append(f"缺少关键文案：{required}")
    return errors


def main() -> int:
    presentation = build()
    errors = audit(presentation)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(OUT_PATH)
    reopened = Presentation(str(OUT_PATH))
    errors.extend(f"回读失败：{item}" for item in audit(reopened))
    if errors:
        for item in errors:
            print(item)
        return 1
    print(f"已生成 {OUT_PATH}")
    print(f"{TOTAL_SLIDES} 页，口播 {SPOKEN_SECONDS} 秒，4 个 16:9 播放框")
    return 0


if __name__ == "__main__":
    sys.exit(main())
