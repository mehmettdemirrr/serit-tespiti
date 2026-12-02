import numpy as np
import pytest

WIDTH, HEIGHT = 1280, 720


@pytest.fixture
def size():
    """Kare boyutu (genişlik, yükseklik) — OpenCV sırası."""
    return (WIDTH, HEIGHT)


@pytest.fixture
def frame():
    """Rastgele BGR kare (H×W×3, uint8)."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
