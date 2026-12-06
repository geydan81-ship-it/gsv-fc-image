# ============================================================
# GPT-SoVITS（main 分支 / 支持 v2ProPlus 732 词表 + 704 频谱）
# 交付物：阿里云函数计算 FC 3.0 自定义镜像，监听 9000
#
# 【为什么不再用 ACR 构建】
#   ACR 国内构建机 git clone github.com 会 "Encountered end of file"，
#   海外构建机又受个人版 30 分钟硬超时限制（pip 装完就超时）。
#   现在改由 GitHub Actions 构建并推送 ACR：
#     - 构建机本身就在 GitHub 机房，clone / PyPI / HuggingFace 都是内网级速度
#     - Actions 单任务 6 小时上限，不再有 30 分钟天花板
#     - 日志在 Actions 页面可整段下载，不用一页页翻
#   工作流文件见 ci-build-image.yml（放到仓库 .github/workflows/build-image.yml）
#
# 底座 pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime：
#   自带 torch 2.5.1 + torchaudio 2.5.1 + torchvision 0.20.1，
#   CUDA 12.4 + cuDNN 9，Python 3.11（/opt/conda）。
#   不再下载 2.5GB torch + 一堆 nvidia-* 轮子。
# ============================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# 构建期可变参数：默认走 PyPI 官方源 + HuggingFace 官方源（GitHub Actions 上最快），
# 若改回国内环境构建，用 --build-arg PIP_INDEX=... HF_PRIMARY=... 覆盖即可。
ARG PIP_INDEX=https://pypi.org/simple
ARG PIP_HOST=pypi.org
ARG HF_PRIMARY=https://huggingface.co
ARG HF_FALLBACK=https://hf-mirror.com

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/GPT-SoVITS \
    MPLBACKEND=Agg \
    PIP_INDEX_URL=${PIP_INDEX} \
    PIP_TRUSTED_HOST=${PIP_HOST} \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

# ---------- 系统依赖 ----------
# build-essential + cmake + pkg-config：pyopenjtalk / jieba / mecab 需要现场编译
# ffmpeg + libsndfile1 + libsox-dev：音频读写
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake pkg-config \
      git wget curl unzip \
      ffmpeg libsndfile1 libsox-dev libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# ---------- 构建工具：锁版本 ----------
# setuptools 80+ 移除了 pkg_resources，老包 setup.py 会直接报错；
# Cython 3 对 GPT-SoVITS 里的 .pyx 语法更严格；ninja 加速 cmake 构建。
RUN python -m pip install --no-cache-dir --progress-bar off --upgrade pip wheel && \
    python -m pip install --no-cache-dir --progress-bar off \
      "setuptools<70" "Cython<3" ninja

# ---------- 自检底座 ----------
# 若底座不含 torchaudio，这里立刻失败，而不是等装完才发现 torch 被顶掉。
RUN python -c "import torch, torchaudio, sys; \
    print('BASE python', sys.version.split()[0]); \
    print('BASE torch', torch.__version__, '| torchaudio', torchaudio.__version__); \
    print('BASE cuda', torch.version.cuda)"

# ---------- 拉取最新版 GPT-SoVITS ----------
WORKDIR /app
RUN git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git

WORKDIR /app/GPT-SoVITS

# ---------- 钉死 torch 三件套 + transformers ----------
# requirements.txt 里 torchaudio 没版本号，不锁会被 pip 换成最新版，
# 连带把 torch 换掉、重新下载几个 G。
#
# transformers 必须钉 4.51.3：底座 torch 是 2.5.1，而 transformers 4.52.4 起
# 引入 CVE-2025-32434 的强制检查，加载 BERT 时会抛
#   ValueError: ... require users to upgrade torch to at least v2.6
# 导致容器启动即崩。4.51.3 无此检查，且在上游 requirements 的 >=4.51 范围内，
# peft 0.17.1 也兼容（无最低版本要求），有 py3-none-any wheel。
RUN printf 'torch==2.5.1\ntorchaudio==2.5.1\ntorchvision==0.20.1\ntransformers==4.51.3\n' > /tmp/constraints.txt

# ---------- 安装依赖（已裁剪）----------
# 只删推理链完全不引用的包（已逐个核对 TTS.py / TextPreprocessor.py /
# tools/audio_sr.py 的 import）：
#   funasr、modelscope（含巨大依赖树）、ctranslate2、av、faster-whisper、
#   gradio、tensorboard、onnxruntime-**gpu**
# 必须保留：peft / transformers / pytorch-lightning / torchmetrics（TTS.py 直接 import）、
#           韩语粤语包（体积小，避免 ImportError）
# 同时删掉 requirements 首行的 --no-binary=opencc：那行会强制 opencc 源码编译
# （CMake + C++，慢且易断），x86_64 上有现成 manylinux wheel。
#
# 注意 onnxruntime 不能真的删掉：requirements 里写的是 onnxruntime-**gpu**（体积大），
# 但中文多音字 G2PW 走 text/g2pw/onnx_api.py，那个文件顶部直接 `import onnxruntime`，
# 只做 CPU 推理。所以下面显式装 CPU 版 onnxruntime（十几 MB），而不是 GPU 版。
#
# matplotlib 必须显式装回来：上游 requirements 里没有它，之前是作为 gradio /
# funasr 的传递依赖顺带装上的。AR/modules/lr_schedulers.py 顶层 `from matplotlib
# import pyplot`，缺了它容器启动即 ModuleNotFoundError: No module named 'matplotlib'。
#
# resampy 同理必须显式装：TTS_infer_pack/TTS.py 的 _resampy_gpu_filter() 里是
# **函数内懒加载** `import resampy`，只在该 (sr0,sr1) 首次出现、且真的走到
# _set_prompt_semantic（即第一次朗读、设置参考音频）时才执行。
# 上游 requirements.txt 里没有 resampy（librosa 0.10 起不再依赖它），
# 后果就是：服务能起、默认权重能加载、/tts 一调就
#   400 {"Exception":"No module named 'resampy'"}
# 必须装。
RUN sed -i '/^--no-binary/d' requirements.txt && \
    grep -viE '^(funasr|modelscope|ctranslate2|av|gradio|tensorboard|onnxruntime)' \
      requirements.txt > /tmp/req.txt && \
    echo "---- 裁剪后的依赖清单 ----" && cat /tmp/req.txt && \
    python -m pip install --no-cache-dir --progress-bar off \
      -c /tmp/constraints.txt -r /tmp/req.txt && \
    python -m pip install --no-cache-dir --progress-bar off \
      -c /tmp/constraints.txt matplotlib resampy==0.4.3 onnxruntime && \
    rm -f /tmp/req.txt

# ---------- 下载预训练模型 ----------
# 注意：绝不能加 wget 的 --show-progress。ACR/CI 会把每一行进度记成一条日志，
# 一个 zip 就刷上万行，把真正的报错埋掉。
# 这里做「官方源 → 国内镜像」双通道：官方源失败自动退回 hf-mirror。
RUN set -eu; \
    dl() { \
      p="$1"; o="$2"; \
      for b in "$HF_PRIMARY" "$HF_FALLBACK"; do \
        rm -f "$o"; \
        if wget -q --tries=3 --timeout=60 -O "$o" "$b/$p" && [ -s "$o" ]; then \
          echo "[download ok] $b/$p"; return 0; \
        fi; \
        echo "[download retry] $b/$p"; \
      done; \
      echo "[download FAILED] $p" >&2; return 1; \
    }; \
    PT="XXXXRT/GPT-SoVITS-Pretrained/resolve/main"; \
    dl "$PT/pretrained_models.zip" /tmp/pm.zip; \
    unzip -q -o /tmp/pm.zip -d /app/GPT-SoVITS; rm -f /tmp/pm.zip; \
    rm -rf /app/GPT-SoVITS/GPT_SoVITS/pretrained_models && \
    ln -s /app/GPT-SoVITS/pretrained_models /app/GPT-SoVITS/GPT_SoVITS/pretrained_models; \
    dl "$PT/G2PWModel.zip" /tmp/g2.zip; \
    unzip -q -o /tmp/g2.zip -d /app/GPT-SoVITS/text; rm -f /tmp/g2.zip; \
    NLTK="$(python -c 'import sys;print(sys.prefix)')"; \
    dl "$PT/nltk_data.zip" /tmp/nltk.zip; \
    unzip -q -o /tmp/nltk.zip -d "$NLTK"; rm -f /tmp/nltk.zip; \
    OJ="$(python -c 'import os,pyopenjtalk;print(os.path.dirname(pyopenjtalk.__file__))')"; \
    dl "$PT/open_jtalk_dic_utf_8-1.11.tar.gz" /tmp/oj.tar.gz; \
    tar -xzf /tmp/oj.tar.gz -C "$OJ"; rm -f /tmp/oj.tar.gz; \
    echo "---- 模型目录 ----" && ls -1 pretrained_models || true

# ---------- 导入自检（构建期拦住「构建成功但一启动就崩」）----------
# 之前踩过：镜像构建成功、FC 冷启动才报 ModuleNotFoundError: matplotlib。
# 这里在构建阶段就把 TTS 的完整 import 链跑一遍，缺包立刻失败。
#
# 【必须和 api_v2.py 的运行期 sys.path 一致】
# api_v2.py 在导入前执行：
#     now_dir = os.getcwd()
#     sys.path.append(now_dir)
#     sys.path.append(now_dir + "/GPT_SoVITS")
# 因为 TTS.py 里 `from AR.xxx import`、cleaner.py 里 `from text import xxx`
# 都依赖 /app/GPT-SoVITS/GPT_SoVITS 这个目录在 sys.path 上（AR / module /
# BigVGAN / text 都在它下面，而不是仓库根目录）。
# 少加第二条路径 → 自检会误报 "No module named 'AR'"，那是假警报。
# 另外不要 import api_v2 做自检：它在模块层就会 TTS_Config/TTS 初始化。
RUN cd /app/GPT-SoVITS && python -c "import os,sys; now=os.getcwd(); sys.path.append(now); sys.path.append(now+'/GPT_SoVITS'); import GPT_SoVITS.TTS_infer_pack.TTS as _t; import GPT_SoVITS.text.cleaner as _c; import matplotlib; print('IMPORT OK  TTS / cleaner 可导入，matplotlib', matplotlib.__version__)" && \
    echo "---- 校验默认权重路径（api_v2.py 从 cwd 下按 GPT_SoVITS/pretrained_models/... 找）----" && \
    test -f "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt" && \
    test -f "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth" && \
    test -d "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large" && \
    echo "DEFAULT WEIGHTS OK  默认权重路径齐全" && \
    python -c "import transformers; v=transformers.__version__; assert v.startswith('4.51.'), ('transformers 版本错误: '+v); print('TRANSFORMERS OK', v)"

# ---------- 首次朗读路径自检（构建期拦住「能起服务但一朗读就 400」）----------
# 真实故障（两次）：
#   400 {"Exception":"No module named 'resampy'"}        ← 英文/日文参考音频要它
#   ModuleNotFoundError: No module named 'onnxruntime'   ← 中文多音字 G2PW 要它
# 共同点：这些依赖都在**运行期第一次朗读**才被 import / 才读模型文件，
# 光 import 一遍模块根本发现不了。所以这里把第一次朗读会碰到的东西真跑一遍。
# 【关键】每项独立 try/except，一次构建就能看到所有缺的包，不用一项一项试。
#   1. resampy 滤波器表（_resampy_gpu_filter 懒加载）
#   2. onnxruntime（text/g2pw/onnx_api.py 顶部 import）
#   3. 中/日/英三语 G2P 真转一遍：
#        中文要 G2PWModel + onnxruntime + jieba_fast + pypinyin + wordsegment
#        日文要 open_jtalk 词典（上面 tar 解到 pyopenjtalk 目录里的那个）
#        英文要 nltk_data（上面解到 sys.prefix 的那个）
#   4. LangSegmenter（text_lang 传 zh/ja 时走 else 分支 → fast_langdetect 语种检测，
#      模型会缓存到 pretrained_models/fast_langdetect，构建期就落进镜像）
RUN cd /app/GPT-SoVITS && python - <<'PY'
import os, sys, traceback
now = os.getcwd()
sys.path.append(now)
sys.path.append(now + "/GPT_SoVITS")

fails = []

def run(name, fn):
    try:
        fn()
        print("CHECK OK   " + name)
    except Exception as exc:
        traceback.print_exc()
        fails.append(name + " -> " + repr(exc))
        print("CHECK FAIL " + name)

def c_resampy():
    import resampy
    win, prec, rolloff = resampy.filters.get_filter("kaiser_best")
    print("   resampy", resampy.__version__, "filter len", len(win))

def c_onnx():
    import onnxruntime
    print("   onnxruntime", onnxruntime.__version__, onnxruntime.get_available_providers())

def mk_text(lang, txt):
    def f():
        from text.cleaner import clean_text
        phones, word2ph, norm = clean_text(txt, lang, "v2")
        assert phones and len(phones) > 0, "空音素"
        assert norm and norm.strip(), "空归一化文本"
        # 注意：上游 text/cleaner.py 里只有 zh / yue 会生成 word2ph，
        # ja / en 走 else 分支，word2ph 恒为 None。这是正常返回值，
        # 不能对它取 len（build #10 就是被这个假警报拦下的）。
        if word2ph is not None:
            assert len(word2ph) == len(norm), "word2ph 与文本长度不一致"
        print("  ", lang, len(phones), "phones  w2p=",
              "None" if word2ph is None else len(word2ph), "|", norm)
    return f

def c_seg():
    from text.LangSegmenter import LangSegmenter
    segs = LangSegmenter.getTexts("你好，hello。")
    assert segs, "返回空"
    print("  ", segs)

run("resampy 滤波器表", c_resampy)
run("onnxruntime (中文 G2PW 依赖)", c_onnx)
run("中文 G2P", mk_text("zh", "你好，今天也要一起练习。"))
run("日文 G2P", mk_text("ja", "こんにちは、今日も一緒に練習しましょう。"))
run("英文 G2P", mk_text("en", "Hello, let us practise together today."))
run("语种检测 LangSegmenter", c_seg)

if fails:
    raise SystemExit("自检失败 %d 项: %s" % (len(fails), fails))
print("ALL CHECKS OK  首次朗读路径全通")
PY

# ---------- FC 适配补丁（构建期就应用，失败立刻暴露）----------
# patch_api.py 做的事：
#   1. 加 GET / 健康检查（必须插在阻塞的 if __name__ == "__main__" 之前）
#   2. /tts 支持请求级 gpt_weights_path / sovits_weights_path
#      （FC 多实例无状态，权重切换不能依赖全局状态）
#   3. 权重方法名用上游真实的 init_t2s_weights / init_vits_weights
COPY patch_api.py /app/patch_api.py
COPY start.sh /app/start.sh
COPY fc_diag.py /app/fc_diag.py
RUN chmod +x /app/start.sh && \
    python /app/patch_api.py && \
    grep -c "__FC_PATCH__" api_v2.py && \
    python -m py_compile api_v2.py && \
    echo "---- 补丁应用成功，语法校验通过 ----"

WORKDIR /app/GPT-SoVITS
ENTRYPOINT ["/app/start.sh"]
