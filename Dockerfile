# ============================================================
# GPT-SoVITS 最新版（main 分支，支持 v2ProPlus）容器镜像
# 用于阿里云函数计算 FC 3.0 自定义镜像部署
# 监听端口 9000（FC 默认 CAPort），绑定 0.0.0.0
#
# 关键：用 PyTorch 官方镜像做底座，自带 torch 2.5.1 + CUDA 12.4 + cuDNN 9，
# 不再下载 908MB torch + 664MB cudnn + 一堆 nvidia-* 库（共约 3-4GB），
# 大幅缩短构建时间、降低 ACR 构建服务 EOF 的概率。
# ============================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    PYTHONPATH=/app/GPT-SoVITS

# ---------- 系统依赖（编译工具 + 音频库）----------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config \
    git wget unzip ffmpeg libsox-dev libsndfile1 libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# ---------- 升级构建工具 ----------
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel Cython

# ---------- 下载最新版 GPT-SoVITS 代码 ----------
WORKDIR /app
RUN git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git

# ---------- 安装项目依赖 ----------
# 不再单独安装 torch/torchaudio：官方 PyTorch 镜像已自带且版本匹配。
# requirements.txt 里的 torchaudio 检查到已安装就不会重复下载。
WORKDIR /app/GPT-SoVITS
RUN pip install --no-cache-dir -r extra-req.txt --no-deps || true
# 不用 --no-build-isolation：pyopenjtalk 源码包的版本号是 0.0.0，
# 加了它会触发 "inconsistent version" 错误。cmake/gcc 已系统级安装，
# 构建隔离环境同样能调用到。
RUN pip install --no-cache-dir -r requirements.txt

# ---------- 下载预训练模型（含 v2ProPlus 的 sv/ 目录）----------
# --tries 自动重试，避免 ACR 构建服务偶发网络中断导致整次构建失败
RUN wget --tries=20 --wait=5 --read-timeout=60 -q --show-progress \
      "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip" \
      -O /tmp/pretrained_models.zip && \
    unzip -q -o /tmp/pretrained_models.zip -d /app/GPT-SoVITS && \
    rm -f /tmp/pretrained_models.zip

RUN wget --tries=20 --wait=5 --read-timeout=60 -q --show-progress \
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
