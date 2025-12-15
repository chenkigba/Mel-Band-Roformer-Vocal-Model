import os
import sys
import time
import yaml
import torch
import numpy as np
import soundfile as sf
from ml_collections import ConfigDict
from .utils import demix_track, get_model_from_config

import warnings

from concurrent.futures import Future, ThreadPoolExecutor
import threading
from typing import Optional

# 全局：MBR 模型的预加载 Future/配置/锁/执行器
_mbr_future: Optional[Future] = None
_mbr_cfg: Optional[dict] = None
_mbr_lock = threading.Lock()
_mbr_executor: Optional[ThreadPoolExecutor] = None


def _get_executor() -> ThreadPoolExecutor:
    global _mbr_executor
    if _mbr_executor is None:
        _mbr_executor = ThreadPoolExecutor(max_workers=1)
    return _mbr_executor


def _load_setup_impl(model_path: str, config_path: str):
    """实际的同步加载实现：加载配置、构建模型、加载权重并返回 (model, config, device)。"""
    torch.backends.cudnn.benchmark = True
    # enable TF32 / faster matmul on supported GPUs
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    with open(config_path) as f:
        config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))

    # decide device early
    if torch.cuda.is_available():
        device_ids = 0
        device = torch.device(f"cuda:{device_ids}")
    else:
        device = torch.device("cpu")
        print("CUDA is not available. Run inference on CPU. It will be very slow...")

    model = get_model_from_config("mel_band_roformer", config)
    if model is None:
        raise ValueError("Failed to create model from config")

    if model_path != "":
        print("Using model: {}".format(model_path))
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)

    return model.to(device), config, device


def preload_global_model(model_path: str, config_path: str) -> Future:
    """幂等预加载：首次调用启动后台加载，之后复用同一个 Future。"""
    global _mbr_future, _mbr_cfg
    if _mbr_future is None:
        with _mbr_lock:
            if _mbr_future is None:
                _mbr_cfg = {"model_path": model_path, "config_path": config_path}
                _mbr_future = _get_executor().submit(
                    _load_setup_impl, model_path, config_path
                )
    else:
        if _mbr_cfg and (
            _mbr_cfg.get("model_path") != model_path
            or _mbr_cfg.get("config_path") != config_path
        ):
            print(
                f"[MBR] 已有已在加载/已加载的模型({_mbr_cfg}), 忽略新的预加载请求(model_path={model_path}, config_path={config_path})"
            )
    return _mbr_future


warnings.filterwarnings("ignore")


def process_audio_file(
    audio_file_path: str,
    model_path: str,
    config_path: str,
    vocal_save_path: str,
    acc_save_path: str,
) -> tuple[str, str]:
    """
    分离音频文件中的人声和伴奏

    Args:
        audio_file_path: 输入音频文件路径
        model_path: 模型文件路径
        config_path: 配置文件路径
        vocal_save_path: 人声保存路径
        acc_save_path: 伴奏保存路径

    Returns:
        tuple[str, str]: (vocal_save_path, acc_save_path) 人声和伴奏的输出路径
    """
    model, config, device = setup(model_path, config_path)

    start_time = time.time()
    model.eval()

    instruments = config.training.instruments
    if config.training.target_instrument is not None:
        instruments = [config.training.target_instrument]

    first_chunk_time = None

    mix, sr = sf.read(audio_file_path, dtype="float32")
    original_mono = False
    if len(mix.shape) == 1:
        original_mono = True
        mix = np.stack([mix, mix], axis=-1)

    mixture = torch.from_numpy(mix.T).float().pin_memory()

    if first_chunk_time is not None:
        total_length = mixture.shape[1]
        num_chunks = (
            total_length
            + config.inference.chunk_size // config.inference.num_overlap
            - 1
        ) // (config.inference.chunk_size // config.inference.num_overlap)
        estimated_total_time = first_chunk_time * num_chunks
        print(
            f"Estimated total processing time for this track: {estimated_total_time:.2f} seconds"
        )
        sys.stdout.write(
            f"Estimated time remaining: {estimated_total_time:.2f} seconds\r"
        )
        sys.stdout.flush()

    res, first_chunk_time = demix_track(
        config, model, mixture, device, first_chunk_time
    )

    # 读取原始音频并获取其格式信息
    audio_file_info = sf.info(audio_file_path)
    original_subtype = audio_file_info.subtype
    file_format = os.path.splitext(audio_file_path)[1][1:]
    for instr in instruments:
        vocals_output = res[instr].T
        if original_mono:
            vocals_output = vocals_output[:, 0]
        sf.write(
            vocal_save_path,
            vocals_output,
            sr,
            format=file_format,
            subtype=original_subtype,
        )

    # 为了得到与混音相减得到伴奏，确保两者形状一致
    vocals_output = res[instruments[0]].T
    # 原始为单声道时，前面已将 mix 扩展为 2 声道；
    # 这里需要把人声也对齐为与 mix 相同的形状再做减法，避免广播错误。
    if original_mono:
        if vocals_output.ndim == 1:
            vocals_output = np.stack([vocals_output, vocals_output], axis=-1)
        elif vocals_output.ndim == 2 and vocals_output.shape[1] == 1:
            vocals_output = np.repeat(vocals_output, 2, axis=1)

    instrumental = mix - vocals_output
    sf.write(
        acc_save_path, instrumental, sr, format=file_format, subtype=original_subtype
    )

    print("Elapsed time: {:.2f} sec".format(time.time() - start_time))
    return vocal_save_path, acc_save_path


def process_from_memory(
    audio: torch.Tensor,
    sr: int,
    model_path: str,
    config_path: str,
    vocal_save_path: str,
    acc_save_path: str,
    file_format: str = "wav",
    subtype: str = "PCM_16",
) -> tuple[str, str]:
    """
    从内存中的音频数据分离人声与伴奏，且仅接受 pydub_to_torchaudio 返回的结果。

    要求：
        - audio: torch.Tensor，形状 [C, T]（channels first），幅度建议在 [-1, 1]，dtype 任意将转为 float32
        - sr: 采样率（与 audio 匹配）

    Args:
        audio: torch.Tensor [C, T]
        sr: 采样率
        model_path: 模型文件路径
        config_path: 配置文件路径
        vocal_save_path: 人声保存路径
        acc_save_path: 伴奏保存路径
        file_format: 输出文件格式（如 "wav", "flac"），默认 "wav"
        subtype: 输出编码（如 "PCM_16", "PCM_24", "FLOAT"），默认 "PCM_16"

    Returns:
        tuple[str, str]: (vocal_save_path, acc_save_path) 人声和伴奏的输出路径
    """
    model, config, device = setup(model_path, config_path)

    start_time = time.time()
    model.eval()

    instruments = config.training.instruments
    if config.training.target_instrument is not None:
        instruments = [config.training.target_instrument]

    first_chunk_time = None

    # 仅接受 torch.Tensor，且形状 [C, T]
    if not isinstance(audio, torch.Tensor):
        raise TypeError(
            "process_from_memory 仅接受 pydub_to_torchaudio 返回的 torch.Tensor（形状 [C, T]）"
        )

    x = audio.detach().cpu()
    if x.ndim != 2:
        raise ValueError("audio 形状必须为 [C, T]")

    C, T = x.shape
    original_mono = False
    if C == 1:
        original_mono = True
        x = x.repeat(2, 1)  # 扩展为双声道 [2, T]
        C = 2
    elif C != 2:
        raise ValueError(f"仅支持 1 或 2 声道输入（收到 C={C}）")

    # 模型期望 [C, T]
    mixture = x.to(torch.float32).contiguous().pin_memory()

    if first_chunk_time is not None:
        total_length = mixture.shape[1]
        num_chunks = (
            total_length
            + config.inference.chunk_size // config.inference.num_overlap
            - 1
        ) // (config.inference.chunk_size // config.inference.num_overlap)
        estimated_total_time = first_chunk_time * num_chunks
        print(
            f"Estimated total processing time for this track: {estimated_total_time:.2f} seconds"
        )
        sys.stdout.write(
            f"Estimated time remaining: {estimated_total_time:.2f} seconds\r"
        )
        sys.stdout.flush()

    res, first_chunk_time = demix_track(
        config, model, mixture, device, first_chunk_time
    )

    # 写出人声：res[instr] 形状通常为 [C, T]，写文件需要 [T] 或 [T, C]
    # 用 mix_np（[T, C]）参与伴奏计算
    mix_np = x.T.numpy().astype(np.float32, copy=False)  # [T, C]

    for instr in instruments:
        vocals_output = res[instr].T  # [T, C]
        if original_mono:
            vocals_output = vocals_output[:, 0]  # 写出单声道人声
        sf.write(
            vocal_save_path,
            vocals_output,
            sr,
            format=file_format,
            subtype=subtype,
        )

    # 计算伴奏（混音 - 人声），注意形状对齐
    vocals_output = res[instruments[0]].T  # [T, C]
    if original_mono:
        if vocals_output.ndim == 1:
            vocals_output = np.stack([vocals_output, vocals_output], axis=-1)
        elif vocals_output.ndim == 2 and vocals_output.shape[1] == 1:
            vocals_output = np.repeat(vocals_output, 2, axis=1)

    instrumental = mix_np - vocals_output  # [T, C]
    sf.write(
        acc_save_path,
        instrumental,
        sr,
        format=file_format,
        subtype=subtype,
    )

    print("Elapsed time: {:.2f} sec".format(time.time() - start_time))
    return vocal_save_path, acc_save_path


def process_from_memory_to_tensor(
    audio: torch.Tensor,
    sr: int,
    model_path: str,
    config_path: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从内存中的音频张量分离人声与伴奏，并直接返回 torch.Tensor。

    要求：
        - audio: torch.Tensor，形状 [C, T]（channels first），幅度建议在 [-1, 1]
        - sr: 采样率（与 audio 匹配）

    Returns:
        (vocals_tensor, instrumental_tensor)
        - vocals_tensor: torch.FloatTensor，形状 [C, T]，C 与输入一致（单声道则返回 1 通道）
        - instrumental_tensor: torch.FloatTensor，形状 [C, T]，C 与输入一致
    """
    model, config, device = setup(model_path, config_path)

    start_time = time.time()
    model.eval()

    instruments = config.training.instruments
    if config.training.target_instrument is not None:
        instruments = [config.training.target_instrument]

    # 仅接受 torch.Tensor，且形状 [C, T]
    if not isinstance(audio, torch.Tensor):
        raise TypeError(
            "process_from_memory_to_tensor 仅接受 torch.Tensor（形状 [C, T]）"
        )
    x = audio.detach().cpu()
    if x.ndim != 2:
        raise ValueError("audio 形状必须为 [C, T]")

    C, T = x.shape
    original_mono = False
    if C == 1:
        original_mono = True
        x_for_model = x.repeat(2, 1)  # 扩展为双声道 [2, T]
    elif C == 2:
        x_for_model = x
    else:
        raise ValueError(f"仅支持 1 或 2 声道输入（收到 C={C}）")

    mixture = x_for_model.to(torch.float32).contiguous().pin_memory()

    # 执行分离（demix_track 返回 numpy 数组）
    res, _ = demix_track(config, model, mixture, device, None)

    # 取目标人声 stem（或唯一 stem）并转为 torch.Tensor，形状 [2, T]
    target_instr = instruments[0]
    vocals_np = res[target_instr].astype(np.float32, copy=False)  # [2, T]
    vocals_t = torch.from_numpy(vocals_np)

    # 计算伴奏：mix - vocals（保持 torch，先在 2 通道上计算）
    instrumental_t = mixture - vocals_t

    # 若原始为单声道，返回单声道（与输入一致）
    if original_mono:
        vocals_t = vocals_t[:1, :].contiguous()
        instrumental_t = instrumental_t[:1, :].contiguous()
    else:
        # 保证与输入通道一致（输入若为双声道，已对齐）
        vocals_t = vocals_t.contiguous()
        instrumental_t = instrumental_t.contiguous()

    print("Elapsed time: {:.2f} sec".format(time.time() - start_time))
    return vocals_t, instrumental_t


def setup(model_path, config_path):
    """
    若已通过 preload_global_model 触发加载，则等待并复用该模型；
    否则按原逻辑同步加载一次。
    """
    global _mbr_future
    if _mbr_future is not None:
        return _mbr_future.result()
    return _load_setup_impl(model_path, config_path)
