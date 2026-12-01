# 焕颜相机 BeautyCam

<p align="center">
  <img src="assets/canva.png" alt="BeautyCam 项目总览" width="100%">
</p>

**📄 [课程知识点图文解答（GitHub Pages）](https://guts-yang.github.io/BeautyCam/)** —— 公式、变量说明与效果对照都在这一页。

不想安装环境时，可直接打开在线演示：[beauty-cam.streamlit.app](https://beauty-cam.streamlit.app)。上传的图片只在进程内存中处理，不持久化保存。

## 课程与选题

- 课程：《数字图像处理》课程设计
- 选题：人脸美颜相机——肤色保护与细节增强

默认课程流水线使用传统图像处理方法，不使用深度学习。

另提供[可选高精度分割实验](report/b_modules.md#可选高精度分割实验)：使用预训练 BiSeNet 深度学习模型，独立入口为 `tools/skin_precision_app.py`，不替换课程默认配置，也不计入纯传统方法验收。

## 课程要求

**目的**

- 掌握空间域增强、频率域增强、图像复原、彩色图像处理等基本方法；
- 能综合应用这些方法，完成一个可运行的图像处理系统；
- 能撰写设计报告，说明用法、结构与结果。

**本题要求**

1. 色彩空间转换与肤色区域检测；
2. 空间域滤波平滑皮肤，同时保护边缘；
3. 频率域高斯低通/高通组合，实现磨皮与细节增强；
4. 直方图均衡或伽马校正改善曝光；
5. 对轻微运动模糊进行复原；
6. 彩色增强与白平衡，避免肤色偏色；
7. 主观评价为主，辅以边缘保持指标。

**设计工作要求**

- 程序对合法输入能正确运行，并得到正确结果；
- 方法、流程与数据结构设计合理；
- 完成课程设计报告：说明程序如何使用、采用什么结构与算法、调试中遇到什么问题以及如何解决。

**成绩评定**（五项各 20%）

- 正确性：程序能正常执行，对合法数据都能得到正确结果；
- 设计合理性：程序架构合理，算法应用正确；
- 程序功能：完成基本功能，并按功能的复杂与完善程度加分；
- 运行及答辩：能讲清设计思路与技术亮点，熟练演示并回答提问，PPT 结构清晰；
- 大作业报告：内容完整，给出设计过程、方法与实验结果，并用图文分析。

## 快速上手

在仓库根目录按顺序执行。需要 Python 3.10 或 3.12，依赖见 `requirements.txt`。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$outputRoot = Join-Path $env:TEMP "BeautyCamOutput"
.\.venv\Scripts\python.exe src/main.py --input assets/test-images/lena512.BMP --mode process --output-root $outputRoot
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/main.py --input assets/test-images/lena512.BMP --mode process
python -m streamlit run src/app.py
```

处理结果写在 `data/output/<run_id>/`（若指定了 `--output-root`，则写在该目录下的 `data/output/<run_id>/`）。Streamlit 启动后，按终端里给出的地址在浏览器打开即可上传图片。Windows 下建议把 `--output-root` 指到仅含英文字符的可写目录。
