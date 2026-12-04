# -*- coding: utf-8 -*-
"""给官方 api_v2.py 打补丁，适配阿里云函数计算（FC）。

两个补丁：
  1) GET / 健康检查路由 —— FC 启动探测需要 200（api_v2.py 原本无此路由）
  2) POST /tts 支持请求级权重 gpt_weights_path / sovits_weights_path
     —— FC 可能把"切权重"和"合成"两次请求路由到不同实例，
        必须能在一次 /tts 请求内完成切换，才是无状态安全的。

幂等：重复运行不会重复打补丁。
"""
from pathlib import Path

api = Path("/app/GPT-SoVITS/api_v2.py")
src = api.read_text(encoding="utf-8")

MARKER = "# __FC_PATCH__"
if MARKER in src:
    print("补丁已存在，跳过")
    raise SystemExit(0)

changed = 0

# ---------- 补丁 1：TTS_Request 增加权重字段 ----------
# api_v2.py 里 TTS_Request 有 "text: str = None"
needle1 = "class TTS_Request(BaseModel):\n    text: str = None"
repl1 = ("class TTS_Request(BaseModel):\n"
         "    # __FC_PATCH__ 请求级权重（FC 无状态兼容）\n"
         "    gpt_weights_path: str = None\n"
         "    sovits_weights_path: str = None\n"
         "    text: str = None")
if needle1 in src:
    src = src.replace(needle1, repl1, 1)
    changed += 1
    print("[1/3] 已加请求级权重字段")
else:
    print("[1/3] 警告：未找到 TTS_Request 定义，跳过权重字段")

# ---------- 补丁 2：tts_post_endpoint 合成前切换权重 ----------
# 真实代码：
#   @APP.post("/tts")
#   async def tts_post_endpoint(request: TTS_Request, raw_request: Request):
#       req = request.dict()
#       request_body = await raw_request.json()
needle2 = ('    req = request.dict()\n'
           '    request_body = await raw_request.json()')
repl2 = ('    req = request.dict()\n'
         '    request_body = await raw_request.json()\n'
         '    # __FC_PATCH__ 请求级权重切换（无状态兼容）\n'
         '    _gp = req.pop("gpt_weights_path", None)\n'
         '    _sp = req.pop("sovits_weights_path", None)\n'
         '    if _gp:\n'
         '        await _run_in_threadpool_shielded(tts_pipeline.set_gpt_weights, _gp)\n'
         '    if _sp:\n'
         '        await _run_in_threadpool_shielded(tts_pipeline.set_sovits_weights, _sp)')
if needle2 in src:
    src = src.replace(needle2, repl2, 1)
    changed += 1
    print("[2/3] 已加请求级权重切换")
else:
    print("[2/3] 警告：未找到 tts_post_endpoint body，跳过")

# ---------- 补丁 3：GET / 健康检查 ----------
src += ('\n\n# __FC_PATCH__ 健康检查路由\n'
        '@APP.get("/")\n'
        'async def _fc_healthcheck():\n'
        '    return {"status": "ok", "service": "gpt-sovits-v2proplus"}\n')
changed += 1
print("[3/3] 已加 / 健康检查路由")

api.write_text(src, encoding="utf-8")
print(f"补丁完成，共 {changed} 处")
