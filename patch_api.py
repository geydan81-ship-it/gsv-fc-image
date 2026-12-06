# -*- coding: utf-8 -*-
"""给官方 api_v2.py 打补丁，适配阿里云函数计算（FC）。

三个补丁：
  1) TTS_Request 增加请求级权重字段 gpt_weights_path / sovits_weights_path
     —— FC 可能把"切权重"和"合成"两次请求路由到不同实例，
        必须能在一次 /tts 请求内完成切换，才是无状态安全的。
  2) tts_post_endpoint 在合成前按需切换权重
  3) GET / 健康检查路由 —— FC 启动探测需要 200

关键细节（前几版踩过的坑）：
  * 上游方法是 init_t2s_weights / init_vits_weights，
    不是 set_gpt_weights / set_sovits_weights。
  * 健康检查必须插在 `if __name__ == "__main__":` 之前：
    api_v2.py 末尾的 __main__ 块里是阻塞的 uvicorn.run，
    路由追加到文件最末尾永远不会被注册。

幂等：重复运行不会重复打补丁。
任一补丁打不上直接退出非 0，让容器启动失败并暴露原因，而不是静默带病运行。
"""
import sys
from pathlib import Path

api = Path("/app/GPT-SoVITS/api_v2.py")
src = api.read_text(encoding="utf-8")

MARKER = "# __FC_PATCH__"
if MARKER in src:
    print("补丁已存在，跳过")
    raise SystemExit(0)

errors = []

# ---------- 补丁 1：TTS_Request 增加权重字段 ----------
needle1 = "class TTS_Request(BaseModel):\n    text: str = None"
repl1 = ("class TTS_Request(BaseModel):\n"
         "    # __FC_PATCH__ 请求级权重（FC 无状态兼容）\n"
         "    gpt_weights_path: str = None\n"
         "    sovits_weights_path: str = None\n"
         "    text: str = None")
if needle1 in src:
    src = src.replace(needle1, repl1, 1)
    print("[1/3] 已加请求级权重字段")
else:
    errors.append("未找到 TTS_Request 定义")

# ---------- 补丁 2：tts_post_endpoint 合成前切换权重 ----------
# 上游真实代码：
#   @APP.post("/tts")
#   async def tts_post_endpoint(request: TTS_Request, raw_request: Request):
#       req = request.dict()
#       request_body = await raw_request.json()
#       raw_streaming_mode = ...
needle2 = ('    req = request.dict()\n'
           '    request_body = await raw_request.json()')
repl2 = ('    req = request.dict()\n'
         '    request_body = await raw_request.json()\n'
         '    # __FC_PATCH__ 请求级权重切换（无状态兼容）\n'
         '    _gp = req.pop("gpt_weights_path", None)\n'
         '    _sp = req.pop("sovits_weights_path", None)\n'
         '    if _gp:\n'
         '        async with _tts_pipeline_lock:\n'
         '            await _run_in_threadpool_shielded(tts_pipeline.init_t2s_weights, _gp)\n'
         '    if _sp:\n'
         '        async with _tts_pipeline_lock:\n'
         '            await _run_in_threadpool_shielded(tts_pipeline.init_vits_weights, _sp)\n'
         '    if _gp or _sp:\n'
         '        # __FC_PATCH__ 换完权重必须丢弃旧模型算出的参考音频缓存。\n'
         '        # 上游 run() 只在「参考音频路径变化」时才重算 prompt_semantic，\n'
         '        # 而 init_vits_weights / init_t2s_weights 都不碰 prompt_cache，\n'
         '        # 于是旧模型的语义 token 和 refer_spec 会被新模型直接复用：\n'
         '        # v2ProPlus 解码要用 refer_spec[0][1]（16k 波形）做说话人条件，\n'
         '        # 拿到旧的 None 就只会解出全零静音（HTTP 200 + 1 秒空白）。\n'
         '        async with _tts_pipeline_lock:\n'
         '            tts_pipeline.prompt_cache = {\n'
         '                "ref_audio_path": None,\n'
         '                "prompt_semantic": None,\n'
         '                "refer_spec": [],\n'
         '                "prompt_text": None,\n'
         '                "prompt_lang": None,\n'
         '                "phones": None,\n'
         '                "bert_features": None,\n'
         '                "norm_text": None,\n'
         '                "aux_ref_audio_paths": [],\n'
         '            }')
if needle2 in src:
    src = src.replace(needle2, repl2, 1)
    print("[2/3] 已加请求级权重切换")
else:
    errors.append("未找到 tts_post_endpoint body")

# ---------- 补丁 3：GET / 健康检查（插在 __main__ 之前）----------
needle3 = 'if __name__ == "__main__":'
repl3 = ('# __FC_PATCH__ 健康检查路由\n'
         '@APP.get("/")\n'
         'async def _fc_healthcheck():\n'
         '    return {"status": "ok", "service": "gpt-sovits-v2proplus"}\n'
         '\n'
         '# __FC_PATCH__ 诊断路由：/diag /filehead /selftest\n'
         '# 上游失败时是 yield 静音（200 + 全零 wav），原因只打到 stdout，\n'
         '# 没开 SLS 日志就等于看不见。这里把它变成可读 JSON。\n'
         'try:\n'
         '    import sys as _fc_sys\n'
         '    _fc_sys.path.insert(0, "/app")\n'
         '    import fc_diag as _fc_diag\n'
         '    _fc_diag.install(APP, tts_pipeline, TTS=TTS, lock=_tts_pipeline_lock)\n'
         'except Exception as _fc_exc:\n'
         '    print("[fc_diag] 安装失败:", _fc_exc)\n'
         '\n'
         'if __name__ == "__main__":')
if needle3 in src:
    src = src.replace(needle3, repl3, 1)
    print("[3/3] 已加 / 健康检查路由（__main__ 之前）")
else:
    errors.append("未找到 __main__ 入口")

if errors:
    print("补丁失败：" + "；".join(errors), file=sys.stderr)
    raise SystemExit(1)

api.write_text(src, encoding="utf-8")
print("补丁完成，共 3 处")
