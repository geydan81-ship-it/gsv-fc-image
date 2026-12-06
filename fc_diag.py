# -*- coding: utf-8 -*-
"""FC 运行期诊断模块。

为什么需要它：
    /tts 在失败时会 `yield 16000, np.zeros(int(16000))`（上游 TTS.py 的两处兜底），
    客户端于是收到 **HTTP 200 + 1 秒静音 wav**，看不出任何原因。
    而真正的原因（预处理切出 0 段 / _infer 抛异常）只打印在容器 stdout，
    FC 没开 SLS 日志时完全看不到。

本模块不参与合成主链路，只在被调用时工作：
    GET  /diag      当前流水线状态 + 最近一次 run() 的异常栈
    GET  /filehead  读 NAS 上某个权重文件的头 16 字节 / 大小 / zip 有效性
    POST /selftest  分步跑一遍「预处理 → 切权重 → 合成」，每步结果与异常栈都返回

设计原则：所有探测都 try/except 包住，永不因为诊断本身把服务搞挂。
"""
import os
import time
import zipfile
import traceback

import numpy as np

# 最近一次 run() 的异常信息（patch 里包装了 TTS.run 才会被填充）
_STATE = {
    "run_calls": 0,
    "run_traceback": None,
    "run_traceback_at": None,
}


def _clip(text, limit=6000):
    s = str(text)
    return s if len(s) <= limit else s[-limit:]


def _audio_stats(audio, sr):
    """把一块音频变成可判断的数字：时长、峰值、RMS。全 0 就是静音。"""
    try:
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return {"samples": 0, "sr": int(sr), "dur_s": 0.0, "peak": 0.0, "rms": 0.0}
        return {
            "samples": int(a.size),
            "sr": int(sr),
            "dur_s": round(float(a.size) / max(1, int(sr)), 3),
            "peak": round(float(np.abs(a).max()), 5),
            "rms": round(float(np.sqrt((a.astype(np.float64) ** 2).mean())), 5),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _cache_summary(pc):
    out = {}
    for key, val in (pc or {}).items():
        try:
            if val is None:
                out[key] = None
            elif isinstance(val, (list, tuple)):
                head = type(val[0]).__name__ if val else "-"
                out[key] = "list(len=%d, head=%s)" % (len(val), head)
            elif hasattr(val, "shape"):
                out[key] = "tensor%s" % (tuple(val.shape),)
            else:
                out[key] = _clip(val, 80)
        except Exception:
            out[key] = "?"
    return out


def snapshot(pipe):
    """当前流水线的关键状态。"""
    cfg = getattr(pipe, "configs", None)
    out = {
        "configs": {},
        "modules": {},
        "prompt_cache": _cache_summary(getattr(pipe, "prompt_cache", None)),
    }
    for key in (
        "version",
        "sampling_rate",
        "hop_length",
        "filter_length",
        "win_length",
        "is_half",
        "device",
        "t2s_weights_path",
        "vits_weights_path",
        "hz",
        "max_sec",
    ):
        try:
            out["configs"][key] = str(getattr(cfg, key, None))
        except Exception:
            out["configs"][key] = "?"
    try:
        out["is_v2pro"] = repr(getattr(pipe, "is_v2pro", None))
    except Exception:
        out["is_v2pro"] = "?"
    for key in (
        "t2s_model",
        "vits_model",
        "sv_model",
        "cnhuhbert_model",
        "bert_model",
        "tokenizer",
        "text_preprocessor",
    ):
        try:
            out["modules"][key] = getattr(pipe, key, "<missing>") is not None
        except Exception:
            out["modules"][key] = "?"
    try:
        import torch

        if torch.cuda.is_available():
            out["gpu_alloc_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
            out["gpu_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 2)
            out["gpu_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1
            )
    except Exception:
        pass
    return out


def filehead(path):
    """判断 NAS 上的权重文件是否完整。

    torch.save 产物是 zip，头 4 字节必须是 50 4b 03 04（"PK"）。
    之前踩过：文件头被写成 30 36（ASCII "06"），torch.load 直接崩在 unpickling。
    """
    info = {"path": path}
    try:
        info["exists"] = os.path.exists(path or "")
        if not info["exists"]:
            return info
        info["size"] = os.path.getsize(path)
        with open(path, "rb") as fh:
            head = fh.read(16)
        info["head_hex"] = " ".join("%02x" % b for b in head)
        info["zip_magic_ok"] = head[:4] == b"PK\x03\x04"
        try:
            info["zip_ok"] = zipfile.is_zipfile(path)
            if info["zip_ok"]:
                with zipfile.ZipFile(path) as zf:
                    info["zip_names"] = zf.namelist()[:5]
        except Exception as exc:
            info["zip_error"] = str(exc)
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _run_arm(pipe, req):
    """完整消费 run() 生成器，把每块音频和异常都记录下来。"""
    result = {"chunks": [], "traceback": None, "elapsed_s": None}
    t0 = time.time()
    gen = None
    try:
        gen = pipe.run(req)
        for item in gen:
            try:
                sr, chunk = item
            except Exception:
                result["chunks"].append({"bad_item": _clip(item, 200)})
                continue
            stat = _audio_stats(chunk, sr)
            stat["silent"] = stat.get("peak", 0) == 0
            result["chunks"].append(stat)
            if len(result["chunks"]) >= 50:
                result["truncated"] = True
                break
    except Exception:
        result["traceback"] = _clip(traceback.format_exc(), 8000)
    finally:
        result["elapsed_s"] = round(time.time() - t0, 2)
        try:
            if gen is not None and hasattr(gen, "close"):
                gen.close()
        except Exception:
            pass
    total = {"samples": 0, "peak": 0.0, "dur_s": 0.0}
    for chunk in result["chunks"]:
        if "samples" in chunk:
            total["samples"] += chunk["samples"]
            total["peak"] = max(total["peak"], chunk.get("peak", 0) or 0)
            total["dur_s"] += chunk.get("dur_s", 0) or 0
    total["dur_s"] = round(total["dur_s"], 2)
    result["total"] = total
    return result


def install(APP, tts_pipeline, TTS=None, lock=None):
    """把诊断路由注册到 api_v2.py 的 APP 上。

    TTS 传入时会包装 TTS.run，把异常栈留在 _STATE 里（不改变原有行为与返回值）。
    """
    if TTS is not None and not getattr(TTS, "_fc_run_wrapped", False):
        orig_run = TTS.run

        def _run(self, inputs):
            _STATE["run_calls"] += 1
            gen = orig_run(self, inputs)
            try:
                for item in gen:
                    yield item
            except Exception:
                _STATE["run_traceback"] = _clip(traceback.format_exc(), 8000)
                _STATE["run_traceback_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                raise

        TTS.run = _run
        TTS._fc_run_wrapped = True

    @APP.get("/diag")
    async def _fc_diag():
        return {
            "state": dict(_STATE),
            "now": snapshot(tts_pipeline),
        }

    @APP.get("/filehead")
    async def _fc_filehead(path: str = None):
        return filehead(path)

    @APP.post("/selftest")
    async def _fc_selftest(payload: dict):
        """分步诊断：比盲猜快一轮构建。

        payload:
            text / text_lang / ref_audio_path / prompt_text / prompt_lang
            gpt_weights_path / sovits_weights_path  (可选，给了就切)
            do_preprocess (默认 true)
            do_run (默认 true)
        """
        import asyncio

        loop = asyncio.get_running_loop()
        out = {"steps": []}

        def step(name, **kw):
            item = {"step": name, "t": time.strftime("%H:%M:%S")}
            item.update(kw)
            out["steps"].append(item)
            return item

        def heavy(fn, *args):
            return loop.run_in_executor(None, fn, *args)

        acquired = False
        if lock is not None:
            await lock.acquire()
            acquired = True
        try:
            step("before", snapshot=snapshot(tts_pipeline))

            # 1) 只看文本预处理：能区分「切出 0 段」和「推理抛异常」
            if payload.get("do_preprocess", True):
                try:
                    pipe = tts_pipeline
                    version = getattr(pipe.configs, "version", "v2")
                    t0 = time.time()
                    segs = await heavy(
                        pipe.text_preprocessor.preprocess,
                        payload.get("text", "你好。"),
                        payload.get("text_lang", "zh"),
                        payload.get("text_split_method", "cut5"),
                        version,
                    )
                    detail = []
                    for seg in segs or []:
                        detail.append(
                            {
                                "len_norm": len(seg.get("norm_text", "")),
                                "n_phones": len(seg.get("phones", [])),
                                "norm_text": _clip(seg.get("norm_text", ""), 60),
                            }
                        )
                    step(
                        "preprocess",
                        version=str(version),
                        segments=len(segs or []),
                        detail=detail,
                        elapsed_s=round(time.time() - t0, 2),
                    )
                except Exception:
                    step(
                        "preprocess",
                        error=_clip(traceback.format_exc(), 8000),
                    )

            # 2) 切换权重（模拟 FC 无状态下的请求级切换）
            gp = payload.get("gpt_weights_path")
            sp = payload.get("sovits_weights_path")
            if gp or sp:
                if gp:
                    try:
                        t0 = time.time()
                        await heavy(tts_pipeline.init_t2s_weights, gp)
                        step("init_t2s_weights", ok=True, elapsed_s=round(time.time() - t0, 2))
                    except Exception:
                        step("init_t2s_weights", ok=False, error=_clip(traceback.format_exc(), 6000))
                if sp:
                    try:
                        t0 = time.time()
                        await heavy(tts_pipeline.init_vits_weights, sp)
                        step("init_vits_weights", ok=True, elapsed_s=round(time.time() - t0, 2))
                    except Exception:
                        step("init_vits_weights", ok=False, error=_clip(traceback.format_exc(), 6000))
                # 关键：切换后必须丢弃旧模型算出的参考音频缓存
                try:
                    tts_pipeline.prompt_cache = {
                        "ref_audio_path": None,
                        "prompt_semantic": None,
                        "refer_spec": [],
                        "prompt_text": None,
                        "prompt_lang": None,
                        "phones": None,
                        "bert_features": None,
                        "norm_text": None,
                        "aux_ref_audio_paths": [],
                    }
                    step("reset_prompt_cache", ok=True)
                except Exception:
                    step("reset_prompt_cache", ok=False, error=_clip(traceback.format_exc(), 2000))
                step("after_switch", snapshot=snapshot(tts_pipeline))

            # 3) 真正合成一次，看每块音频是否静音
            if payload.get("do_run", True):
                req = {
                    "text": payload.get("text", "你好。"),
                    "text_lang": payload.get("text_lang", "zh"),
                    "ref_audio_path": payload.get("ref_audio_path"),
                    "aux_ref_audio_paths": [],
                    "prompt_text": payload.get("prompt_text", ""),
                    "prompt_lang": payload.get("prompt_lang", "zh"),
                    "top_k": int(payload.get("top_k", 15)),
                    "top_p": float(payload.get("top_p", 1.0)),
                    "temperature": float(payload.get("temperature", 1.0)),
                    "text_split_method": payload.get("text_split_method", "cut5"),
                    "batch_size": int(payload.get("batch_size", 1)),
                    "batch_threshold": 0.75,
                    "split_bucket": True,
                    "speed_factor": 1.0,
                    "fragment_interval": 0.3,
                    "seed": -1,
                    "media_type": "wav",
                    "parallel_infer": True,
                    "repetition_penalty": 1.35,
                    "sample_steps": 32,
                    "super_sampling": False,
                    "streaming_mode": False,
                    "return_fragment": False,
                    "fixed_length_chunk": False,
                }
                result = await heavy(_run_arm, *(tts_pipeline, req))
                step("run", **result)
                out["last_run_traceback"] = result.get("traceback")
                out["verdict"] = (
                    "silent"
                    if result["total"]["peak"] == 0
                    else "audio_ok"
                )
        finally:
            if acquired:
                try:
                    lock.release()
                except Exception:
                    pass

        out["state"] = dict(_STATE)
        return out

    print("[fc_diag] 已注册 /diag /filehead /selftest")
