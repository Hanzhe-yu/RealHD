from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageFilter
from skimage.restoration import denoise_nl_means, estimate_sigma

FEATURES = ("rgb", "noise", "entropy")


def scale_uint8(values):
    low, high = values.min(), values.max()
    if low == high:
        return np.zeros_like(values, dtype=np.uint8)
    return ((values - low) / (high - low) * 255).astype(np.uint8)


def noise_map(image):
    pixels = np.asarray(image)
    sigma = np.mean(estimate_sigma(pixels, channel_axis=-1))
    if not np.isfinite(sigma) or sigma == 0:
        return Image.new("RGB", image.size)
    smooth = denoise_nl_means(
        pixels,
        h=1.15 * sigma,
        fast_mode=True,
        patch_size=3,
        patch_distance=3,
        channel_axis=-1,
    )
    residual = pixels - (smooth * 255).astype(np.uint8)
    return Image.fromarray(scale_uint8(residual.astype(np.float32)))


def entropy_map(image):
    resized = image.resize((1024, 1024), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(resized)).float()
    result = torch.zeros(512, 512, 3)
    for index, channel in enumerate(pixels.unbind(dim=2)):
        low, high = torch.aminmax(channel)
        if low == high:
            continue
        bins = ((channel - low) / ((high - low) / 10)).floor().long().clamp_(0, 9)
        blocks = bins.unfold(0, 2, 2).unfold(1, 2, 2).reshape(-1, 4)
        counts = torch.zeros(len(blocks), 10)
        counts.scatter_add_(1, blocks, torch.ones_like(blocks, dtype=counts.dtype))
        probs = counts / 4
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
        result[:, :, index] = entropy.view(512, 512)
    return Image.fromarray(scale_uint8(result.numpy()))


def jpeg_roundtrip(image, **options):
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", **options)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def perturb(image, kind, strength, seed):
    if kind == "gaussian_noise":
        rng = np.random.default_rng(seed)
        pixels = np.asarray(image, dtype=np.float32)
        pixels += rng.standard_normal(pixels.shape, dtype=np.float32) * strength
        return Image.fromarray(pixels.round().clip(0, 255).astype(np.uint8))
    if kind == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=strength))
    if kind == "jpeg":
        return jpeg_roundtrip(image, quality=strength)
    if kind == "clean":
        return image
    raise ValueError(kind)


def extract(image, features, jpeg_source):
    if features == "rgb":
        return image
    noise = noise_map(image)
    if jpeg_source:
        noise = jpeg_roundtrip(noise)
    if features == "noise":
        return noise
    entropy = entropy_map(noise)
    return jpeg_roundtrip(entropy) if jpeg_source else entropy
