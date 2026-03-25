from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFilter, ImageOps


def _flatten_transparency_to_white(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        alpha = img.getchannel("A") if "A" in img.getbands() else img.split()[-1]
        background.paste(img.convert("RGBA"), mask=alpha)
        return background

    if img.mode == "P":
        converted = img.convert("RGBA")
        background = Image.new("RGB", converted.size, (255, 255, 255))
        alpha = converted.getchannel("A")
        background.paste(converted, mask=alpha)
        return background

    return img.convert("RGB")


def load_image(path: Path) -> Image.Image:
    img = Image.open(path)
    return _flatten_transparency_to_white(img)


def to_grayscale(img: Image.Image) -> Image.Image:
    return img.convert("L")


def enhance_for_ocr(img: Image.Image, threshold: int = 170) -> Image.Image:
    gray = ImageOps.autocontrast(img.convert("L"))
    gray = gray.filter(ImageFilter.MedianFilter(size=3))
    bw = gray.point(lambda x: 255 if x > threshold else 0)
    return bw


def enhance_high_contrast(img: Image.Image) -> Image.Image:
    gray = ImageOps.autocontrast(img.convert("L"))
    gray = gray.filter(ImageFilter.MedianFilter(size=3))
    gray = ImageOps.equalize(gray)
    bw = gray.point(lambda x: 255 if x > 145 else 0)
    return bw


def upscale(img: Image.Image, factor: float = 2.0) -> Image.Image:
    width, height = img.size
    return img.resize((int(width * factor), int(height * factor)), Image.Resampling.LANCZOS)


def build_ocr_variants(image_path: Path) -> dict[str, Image.Image]:
    original = load_image(image_path)
    gray = to_grayscale(original)
    enhanced_170 = enhance_for_ocr(original, threshold=170)
    enhanced_155 = enhance_for_ocr(original, threshold=155)
    high_contrast = enhance_high_contrast(original)
    upscaled = upscale(original, factor=2.0)
    upscaled_enhanced = enhance_for_ocr(upscaled, threshold=165)
    upscaled_high_contrast = enhance_high_contrast(upscaled)

    return {
        "original": original,
        "gray": gray,
        "enhanced_170": enhanced_170,
        "enhanced_155": enhanced_155,
        "high_contrast": high_contrast,
        "upscaled": upscaled,
        "upscaled_enhanced": upscaled_enhanced,
        "upscaled_high_contrast": upscaled_high_contrast,
    }