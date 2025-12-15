import time
import numpy as np
import torch
import sys
import torch.nn as nn


def get_model_from_config(model_type, config):
    if model_type == "mel_band_roformer":
        from .models.mel_band_roformer import MelBandRoformer

        model = MelBandRoformer(**dict(config.model))
    else:
        print("Unknown model: {}".format(model_type))
        model = None

    return model


def get_windowing_array(window_size, fade_size, device):
    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)
    window = torch.ones(window_size)
    window[-fade_size:] *= fadeout
    window[:fade_size] *= fadein
    return window.to(device)


def demix_track(config, model, mix, device, first_chunk_time=None):
    C = config.inference.chunk_size
    N = config.inference.num_overlap
    step = C // N
    fade_size = C // 10
    border = C - step
    # optional batched chunking to better utilize GPU
    batch_size = int(getattr(config.inference, "batch_size", 1) or 1)

    if mix.shape[1] > 2 * border and border > 0:
        mix = nn.functional.pad(mix, (border, border), mode="reflect")

    windowing_array = get_windowing_array(C, fade_size, device)
    # precompute windows to avoid cloning per chunk
    window_first = windowing_array.clone()
    window_first[:fade_size] = 1
    window_last = windowing_array.clone()
    window_last[-fade_size:] = 1
    window_mid = windowing_array

    with torch.inference_mode():
        with torch.cuda.amp.autocast():
            if config.training.target_instrument is not None:
                req_shape = (1,) + tuple(mix.shape)
            else:
                req_shape = (len(config.training.instruments),) + tuple(mix.shape)

            mix = mix.to(device, non_blocking=True)
            result = torch.zeros(req_shape, dtype=torch.float32, device=device)
            counter = torch.zeros(req_shape, dtype=torch.float32, device=device)

            total_length = mix.shape[1]
            starts = list(range(0, total_length, step))
            num_chunks = len(starts)

            processed = 0
            first_batch_done = first_chunk_time is not None

            for batch_start in range(0, num_chunks, batch_size):
                batch_indices = starts[batch_start : batch_start + batch_size]

                parts = []
                lengths = []
                for s in batch_indices:
                    part = mix[:, s : s + C]
                    length = part.shape[-1]
                    if length < C:
                        if length > C // 2 + 1:
                            part = nn.functional.pad(
                                input=part, pad=(0, C - length), mode="reflect"
                            )
                        else:
                            part = nn.functional.pad(
                                input=part,
                                pad=(0, C - length, 0, 0),
                                mode="constant",
                                value=0,
                            )
                    parts.append(part)
                    lengths.append(length)

                parts_batch = torch.stack(parts, dim=0)  # (B, s, C)

                if not first_batch_done and processed == 0:
                    batch_start_time = time.time()

                x_batch = model(parts_batch)
                # x_batch shape: (B, s, t) if num_stems==1, else (B, n, s, t)

                if not first_batch_done and processed == 0:
                    batch_time = time.time() - batch_start_time
                    per_chunk_time = batch_time / len(batch_indices)
                    first_chunk_time = per_chunk_time
                    estimated_total_time = per_chunk_time * num_chunks
                    print(
                        f"Estimated total processing time for this track: {estimated_total_time:.2f} seconds"
                    )
                    first_batch_done = True

                # accumulate each chunk in the batch
                for j, s in enumerate(batch_indices):
                    length = lengths[j]
                    # select window
                    if s == 0:
                        window = window_first
                    elif s + C >= total_length:
                        window = window_last
                    else:
                        window = window_mid

                    xj = x_batch[j]
                    result[..., s : s + length] += (
                        xj[..., :length] * window[..., :length]
                    )
                    counter[..., s : s + length] += window[..., :length]

                processed += len(batch_indices)

                if first_chunk_time is not None and processed < num_chunks:
                    time_remaining = first_chunk_time * (num_chunks - processed)
                    sys.stdout.write(
                        f"\rEstimated time remaining: {time_remaining:.2f} seconds"
                    )
                    sys.stdout.flush()

            print()
            estimated_sources = result / counter
            # sanitize and crop on device, then move to cpu
            estimated_sources = torch.nan_to_num(estimated_sources, nan=0.0)
            if mix.shape[1] > 2 * border and border > 0:
                estimated_sources = estimated_sources[..., border:-border]
            estimated_sources = estimated_sources.cpu().numpy()

    if config.training.target_instrument is None:
        return {
            k: v for k, v in zip(config.training.instruments, estimated_sources)
        }, first_chunk_time
    else:
        return {
            k: v for k, v in zip([config.training.target_instrument], estimated_sources)
        }, first_chunk_time
