"""roi.py — Semih. Biçim testleri test_sozlesme.py'de."""

import numpy as np

from lane import config, roi

SHAPE = (720, 1280)


def test_roi_perspektif_kaynak_yamugunu_kapsar():
    assert roi.coverage(config.PERSPECTIVE_SRC, SHAPE) > 0.99


def test_kapsama_disaridaki_cokgende_sifir():
    sky = ((0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2))
    assert roi.coverage(sky, SHAPE) == 0


def test_maske_onbellekte_degistirilemez_ama_roi_mask_kopya_doner():
    mask = roi.roi_mask(SHAPE)
    mask[:] = 0
    assert roi.roi_mask(SHAPE).any()


def test_apply_roi_girdiyi_degistirmez():
    ones = np.ones(SHAPE, np.uint8)
    out = roi.apply_roi(ones)
    assert ones.all() and out is not ones


def test_config_degisirse_yeni_maske_hesaplanir(monkeypatch):
    before = roi.roi_mask(SHAPE).sum()
    monkeypatch.setattr(config, "ROI_VERTICES",
                        ((0.0, 1.0), (0.0, 0.5), (1.0, 0.5), (1.0, 1.0)))
    after = roi.roi_mask(SHAPE)
    assert after.sum() != before
    assert after[SHAPE[0] // 2 :].all()


def test_draw_roi_renkli_ve_ikili_girdide_renkli_kopya_doner():
    color = np.zeros((*SHAPE, 3), np.uint8)
    binary = np.zeros(SHAPE, np.uint8)
    for img in (color, binary):
        out = roi.draw_roi(img)
        assert out.shape == (*SHAPE, 3) and out.any() and not img.any()
