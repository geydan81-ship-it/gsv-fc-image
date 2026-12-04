# ============================================================
# GPT-SoVITS 最新版（main 分支，支持 v2ProPlus）容器镜像
# 用于阿里云函数计算 FC 3.0 自定义镜像部署
# 监听端口 9000（FC 默认 CAPort），绑定 0.0.0.0
# ============================================================
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    PYTHONPATH=/app/GPT-SoVITS

# ---------- 系统依赖 ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    build-essential cmake pkg-config \
    git wget unzip ffmpeg libsox-dev libsndfile1 libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip && \
    python -m pip install --no-cache-dir --upgrade pip setuptools wheel Cython numpy

# ---------- 下载最新版 GPT-SoVITS 代码 ----------
WORKDIR /app
RUN git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git

# ---------- 安装 PyTorch（CUDA 12.4）----------
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

# ---------- 安装项目依赖 ----------
WORKDIR /app/GPT-SoVITS
RUN pip install --no-cache-dir -r extra-req.txt --no-deps || true
# 用 --no-build-isolation 让源码编译包直接使用系统已装的 cmake/gcc，
# 避免构建隔离环境里找不到 cmake（错误 FileNotFoundError: 'cmake'）
RUN pip install --no-cache-dir --no-build-isolation -r requirements.txt

# ---------- 下载预训练模型（含 v2ProPlus 的 sv/ 目录）----------
# 用官方 install.sh 下载的模型包，只取模型部分（跳过 conda/torch 安装）
RUN wget -q --show-progress \
      "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip" \
      -O /tmp/pretrained_models.zip && \
    unzip -q -o /tmp/pretrained_models.zip -d /app/GPT-SoVITS && \
    rm -f /tmp/pretrained_models.zip

RUN wget -q --show-progress \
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
