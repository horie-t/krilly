"""俯瞰の撮影実験 (#192) 用の、全画素の静止画を撮るカメラ。

走行用の :class:`~krilly.hal.camera.Camera` (960x720 の動画、起動時に露出を固定) とは
目的が違う: 遠くの壁の上面は 1 px 前後の細さで写る (#192 の見積もり) ので、

- **全画素 (4608x2592)** で撮る。間引くと遠くの壁が消える
- **焦点を固定する** (``lens_dioptre``、ディオプトリ = 1 / 距離 [m])。オートフォーカスは
  画面の中央 (近くの床) に合いやすく、遠くがぼける。``autofocus=True`` なら 1 回だけ
  合わせて、その位置を記録する
- **2 台目のカメラ** (Pi 5 の 2 つ目の端子) を ``camera_num`` で選べる
- 撮るたびに露出・ゲイン・焦点・色のゲイン・センサーの型番を一緒に返す (後で条件を
  そろえて比べるため)

``picam2`` はテスト用に注入できる (``capture_array`` / ``capture_metadata`` /
``set_controls`` / ``stop`` / ``close`` と ``camera_properties`` を持つもの)。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

#: IMX708 (Camera Module 3 / 3 Wide) の全画素。
FULL_SIZE = (4608, 2592)


@dataclass
class StillShot:
    """1 枚の静止画と、撮ったときの条件。"""

    bgr: object                     # numpy (H, W, 3)、BGR (picamera2 の RGB888 はバイト順が BGR)
    metadata: dict = field(default_factory=dict)
    model: str = ""                 # センサーの型番 ("imx708" = 標準 / "imx708_wide" = Wide)


class StillCamera:
    """全画素の静止画を撮る。``with`` で使う。"""

    def __init__(self, camera_num: int = 0, size: tuple[int, int] = FULL_SIZE,
                 lens_dioptre: float | None = 0.5, autofocus: bool = False,
                 exposure_value: float | None = None, picam2=None) -> None:
        self.size = size
        self.lens_dioptre = lens_dioptre
        if picam2 is None:
            from picamera2 import Picamera2

            picam2 = Picamera2(camera_num)
            config = picam2.create_still_configuration(
                main={"size": size, "format": "RGB888"}, buffer_count=2)
            picam2.configure(config)
            picam2.start()
            time.sleep(1.0)            # AE / AWB が落ち着くのを待つ
        self._picam2 = picam2
        self.model = str(getattr(picam2, "camera_properties", {}).get("Model", ""))
        if exposure_value is not None:
            self.set_ev(exposure_value)
        if autofocus:
            self.autofocus_once()
        elif lens_dioptre is not None:
            self.set_lens(lens_dioptre)

    # -- 設定 -----------------------------------------------------------------
    def set_ev(self, ev: float) -> None:
        """AE の目標を ``ev`` 段ずらす (負で暗く。黒い床では白飛びを避けるのに効く)。"""
        self._picam2.set_controls({"ExposureValue": float(ev)})
        time.sleep(0.5)

    def set_lens(self, dioptre: float, timeout_s: float = 3.0) -> float | None:
        """焦点を手動で固定する (0 = 無限遠、0.5 = 2 m、1.0 = 1 m)。

        **レンズが動き終わるまで待つ**: 指令の直後に撮ると、まだ前の位置のまま写る
        (2026-11-29 の試し撮り: 0.5 を指令して 0.3 s 後の 1 枚が 1.00 のままだった)。
        メタデータの ``LensPosition`` が指令値に 0.05 D 以内で並ぶまで待ち、その値を返す。
        """
        self._picam2.set_controls({"AfMode": 0, "LensPosition": float(dioptre)})
        self.lens_dioptre = dioptre
        t_end = time.monotonic() + timeout_s
        pos = None
        while time.monotonic() < t_end:
            pos = self._picam2.capture_metadata().get("LensPosition")
            if pos is not None and abs(float(pos) - dioptre) <= 0.05:
                return float(pos)
            time.sleep(0.05)
        return None if pos is None else float(pos)

    def autofocus_once(self, timeout_s: float = 3.0) -> float | None:
        """1 回だけオートフォーカスして、合った焦点 (ディオプトリ) で固定する。"""
        p = self._picam2
        if hasattr(p, "autofocus_cycle"):
            p.autofocus_cycle(wait=True)
        else:                          # 古い picamera2 / フェイク
            p.set_controls({"AfMode": 1, "AfTrigger": 0})
            time.sleep(timeout_s)
        pos = p.capture_metadata().get("LensPosition")
        if pos is not None:
            self.set_lens(float(pos))
        return pos

    # -- 撮影 -----------------------------------------------------------------
    def capture(self) -> StillShot:
        """1 枚撮る。条件 (露出・ゲイン・焦点など) は**同じフレームの**メタデータから取る
        (``capture_array`` と ``capture_metadata`` を別々に呼ぶと別のフレームになる)。"""
        p = self._picam2
        if hasattr(p, "capture_request"):
            req = p.capture_request()
            try:
                bgr = req.make_array("main")
                meta = dict(req.get_metadata())
            finally:
                req.release()
        else:
            bgr = p.capture_array("main")
            meta = dict(p.capture_metadata())
        return StillShot(bgr=bgr, metadata=meta, model=self.model)

    def close(self) -> None:
        try:
            self._picam2.stop()
        finally:
            self._picam2.close()

    def __enter__(self) -> "StillCamera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def describe_metadata(meta: dict) -> str:
    """ログ用に、撮影条件を 1 行にする。"""
    exp = meta.get("ExposureTime")
    gain = meta.get("AnalogueGain")
    lens = meta.get("LensPosition")
    cg = meta.get("ColourGains")
    return "露光 %s / ゲイン %s / 焦点 %s / 色のゲイン %s" % (
        "-" if exp is None else f"{exp / 1000:.1f} ms",
        "-" if gain is None else f"{gain:.2f}",
        "-" if lens is None else f"{lens:.2f} D (= {1 / lens:.1f} m)" if lens else "∞",
        "-" if cg is None else f"R {cg[0]:.2f} / B {cg[1]:.2f}",
    )
