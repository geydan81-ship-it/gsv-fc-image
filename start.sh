#!/bin/bash
# 阿里云函数计算容器启动脚本
# FC 要求：监听 $FC_SERVER_PORT（默认 9000），绑定 0.0.0.0
set -e

PORT="${FC_SERVER_PORT:-9000}"
cd /app/GPT-SoVITS

# 打补丁：/ 健康检查 + /tts 请求级权重切换（FC 无状态兼容）
python /app/patch_api.py

echo "启动 GPT-SoVITS api_v2.py，监听 0.0.0.0:${PORT}"
echo "CUDA: $(python -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())' 2>&1)"

# 新版 api_v2.py 原生支持 v2ProPlus（732 词表）
exec python api_v2.py -a 0.0.0.0 -p "${PORT}"
