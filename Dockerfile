# ============================================================
# GPT-SoVITS 最新版（main 分支，支持 v2ProPlus）容器镜像
# 用于阿里云函数计算 FC 3.0 自定义镜像部署
# 监听端口 9000（FC 默认 CAPort），绑定 0.0.0.0
#
# 底座：PyTorch 官方镜像，自带 torch 2.5.1 + torchaudio 2.5.1 +
#       torchvision 0.20.1（Python 3.10）+ CUDA 12.4 + cuDNN 9。
#       不再下载 908MB torch + 664MB cudnn + 一堆 nvidia-* 库，
#       避免 ACR 构建服务 EOF。
#
# 本版针对前几次失败做的关键修正：
#   1. 关掉所有进度条输出（wget --show-progress / pip progress-bar），
#      否则一个 zip 就刷上万行日志，把真正的报错埋掉。
#   2. 删除 requirements.txt 里的 --no-binary=opencc：
#      它会强制 opencc 源码编译（CMake+C++，慢且易断），x86_64 有现成 wheel。
#   3. 用阿里云 PyPI 镜像 + 重试，避免 pypi.org 断连。
#   4. 锁定 torch 三件套版本，防止 requirements 里无版本的 torchaudio 顶掉 torch。
#   5. setuptools<70 / Cython<3：setuptools 80+ 移除 pkg_resources，
#      老包 setup.py 会报错；Cython 3 对 .pyx 语法更严格。
# ============================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/GPT-SoVITS \
    HF_ENDPOINT=https://hf-mirror.com \
    PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    PIP_TRUSTED_HOST=mirrors.aliyun.com \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

# ---------- 系统依赖（编译工具 + 音频库）----------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config \
    git wget unzip ffmpeg libsox-dev libsndfile1 libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# ---------- 构建工具：锁定兼容版本 ----------
RUN python -m pip install --no-cache-dir --progress-bar off --upgrade pip wheel && \
    python -m pip install --no-cache-dir --progress-bar off "setuptools<70" "Cython<3"

# ---------- 自检：确认底座确实自带 torch / torchaudio ----------
# 若基础镜像 tag 不含 torchaudio，这里会立刻失败，而不是等到装完才发现被顶掉。
RUN python -c "import torch, torchaudio; print('BASE torch', torch.__version__, '| torchaudio', torchaudio.__version__)"

# ---------- 下载最新版 GPT-SoVITS 代码 ----------
WORKDIR /app
RUN git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git

WORKDIR /app/GPT-SoVITS

# ---------- 锁定 torch 三件套 ----------
# requirements.txt 里 torchaudio 没有版本号，用 constraints 钉死，
# 防止 pip 解析时把底座自带的 2.5.1 换成别的 torch。
RUN printf 'torch==2.5.1\ntorchaudio==2.5.1\ntorchvision==0.20.1\n' > /tmp/constraints.txt

# ---------- 安装项目依赖（已裁剪，必须塞进 ACR 30 分钟构建上限）----------
# 背景：ACR 个人版构建硬超时 30 分钟，超时后构建服务直接断开，
# 日志表现为 "error reading from server: EOF"，不是某个包编译失败。
#
# 原版 requirements 里有大量只服务于「训练 / ASR / WebUI」的包，
# api_v2.py 的推理链完全不引用它们（已逐个核对 TTS.py / TextPreprocessor.py /
# tools/audio_sr.py 的 import）：
#   funasr + modelscope 依赖树、ctranslate2、av、faster-whisper、
#   gradio、tensorboard、onnxruntime(-gpu)
# 删掉后 pip 解析量和下载量大约减半，这是能塞进 30 分钟的关键。
# 注意：peft / transformers / pytorch-lightning / torchmetrics 被 TTS.py
# 直接 import，必须保留；韩语粤语包体积很小，保留以免 ImportError。
RUN sed -i '/^--no-binary/d' requirements.txt && \
    grep -viE '^(funasr|modelscope|ctranslate2|av|gradio|tensorboard|onnxruntime)' \
      requirements.txt > /tmp/req.txt && \
    echo "---- 裁剪后的依赖清单 ----" && cat /tmp/req.txt && \
    python -m pip install --no-cache-dir --progress-bar off \
      -c /tmp/constraints.txt -r /tmp/req.txt

# ---------- 下载预训练模型（含 v2ProPlus 的 sv/ 目录）----------
# 注意：不要用 --show-progress。ACR 会把每一行进度都记成一行日志，
# 一个 zip 就能刷出上万行，把真正的报错埋掉，还拖慢构建。
RUN wget --tries=20 --wait=5 --read-timeout=60 -q \
      "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip" \
      -O /tmp/pretrained_models.zip && \
    unzip -q -o /tmp/pretrained_models.zip -d /app/GPT-SoVITS && \
    rm -f /tmp/pretrained_models.zip

RUN wget --tries=20 --wait=5 --read-timeout=60 -q \
      "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip" \
      -O /tmp/G2PWModel.zip && \
    unzip -q -o /tmp/G2PWModel.zip -d /app/GPT-SoVITS/text && \
    rm -f /tmp/G2PWModel.zip

# NLTK + openjtalk 词典（中文/日文文本前端需要）
RUN wget -q "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/nltk_data.zip" -O /tmp/nltk_data.zip && \
    unzip -q -o /tmp/nltk_data.zip -d "$(python -c 'import sys;print(sys.prefix)')" && \
    rm -f /tmp/nltk_data.zip && \
    wget -q "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/open_jtalk_dic_utf_8-1.11.tar.gz" -O /tmp/oj.tar.gz && \
    tar -xzf /tmp/oj.tar.gz -C "$(python -c 'import os,pyopenjtalk;print(os.path.dirname(pyopenjtalk.__file__))')" && \
    rm -f /tmp/oj.tar.gz

# ---------- 启动脚本：FC 要求监听 9000，绑定 0.0.0.0 ----------
COPY start.sh /app/start.sh
COPY patch_api.py /app/patch_api.py
RUN chmod +x /app/start.sh

WORKDIR /app/GPT-SoVITS
ENTRYPOINT ["/app/start.sh"]
