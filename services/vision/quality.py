"""Simple image checks shown next to a diagnosis. They do not change the prediction."""
import cv2
import numpy as np


def assess(pixels):
    """pixels: RGB uint8 array."""
    height, width = pixels.shape[:2]
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    red, green, blue = (pixels[..., i].astype(float) for i in range(3))
    coverage = float(((2 * green - red - blue) > 30).mean())
    light = "Too dark" if brightness < 40 else "Too bright" if brightness > 220 else "Good"
    issues = []
    if light != "Good":
        issues.append(light.lower())
    if sharpness <= 100:
        issues.append("blurry")
    if min(height, width) < 224:
        issues.append("low resolution")
    return {"status": "Good" if not issues else "Check: " + ", ".join(issues), "resolution": f"{width}x{height}",
            "brightness": light, "blur": "Sharp" if sharpness > 100 else "Blurry",
            "coverage": f"{coverage:.0%}"}
