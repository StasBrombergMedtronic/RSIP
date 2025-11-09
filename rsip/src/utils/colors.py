import colorsys
import hashlib


def int_to_color(value: int) -> str:
    """
    Converts an integer to a color. Close integers will generate very different colors.

    Args:
        value (int): Input integer.

    Returns:
        str: RGB color.
    """
    # Hash the integer to ensure different values yield distinct outputs
    hash_digest = hashlib.md5(str(value*97).encode()).hexdigest()

    # Use the first three bytes of the hash to create distinct RGB values
    r, g, b = (int(hash_digest[i:i + 2], 16) for i in (0, 2, 4))

    # Normalize RGB values to generate visually distinct colors using HSL
    hue = r / 255.0  # Normalize the first component
    saturation = 0.7  # Fixed saturation for vibrancy
    lightness = 0.5  # Fixed lightness for contrast

    # Convert HSL to RGB
    rgb = colorsys.hls_to_rgb(hue, lightness, saturation)

    return rgb
