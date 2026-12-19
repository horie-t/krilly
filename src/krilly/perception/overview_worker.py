"""俯瞰の画像の読みを、走行と並べて別のプロセスで行う (#194)。

迷路を知らずに姿勢を合わせて読むのは 1 枚 6.5 s ほどかかる (Pi 5、半分の解像度)。
スタートで撮った画像を読み終わるまで待つと観客が飽きるので、**読みは別のプロセスに
渡して、機体はすぐ探索を始める**。読み終わった分から、探索の地図に足す
(:meth:`krilly.strategy.explorer.Explorer.observe_overview`)。

- **別のプロセス** (スレッドではない): 読みは numpy / OpenCV の計算で、Python の GIL を
  持ったままの所も多い。スレッドにすると 50 Hz の制御のループが遅れる
- **``spawn`` で起こす**: 走行のプロセスは picamera2 や SPI のスレッドを持っているので、
  ``fork`` すると子に中途半端なロックが写る。``spawn`` は子で import し直すので起動に
  1〜2 s かかる — 走る前 (:meth:`OverviewWorker.warm_up`) に済ませておく
- **子は 1 スレッドで、優先度を下げる** (``nice``): OpenCV は既定で全コアを使うので、
  そのままだと制御のループのコアまで取る
- **画像は親で縮めてから渡す**: 全画素 (4608×2592) のままだとプロセスの間で 36 MB を
  送ることになる。しきい値も半分の解像度で決めてある (``ReadConfig``)

結果は :meth:`OverviewWorker.poll` で、**待たずに**取り出す (読み終わった分だけ返る)。
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from krilly.perception.overview import (
    CameraModel,
    ReadConfig,
    blind_targets,
    check_known,
    read_walls,
    refine_pose,
    usable_readings,
)


@dataclass(frozen=True)
class OverviewJob:
    """1 枚の読みの頼み。``bgr`` と ``cam`` は縮めた後のもの (:func:`make_job`)。"""

    label: str
    bgr: np.ndarray
    cam: CameraModel
    size: int
    white: frozenset = frozenset()
    #: 姿勢の確かめに使う分かっている壁 (``check_known`` の ``known``)。None なら外周
    known: dict | None = None
    config: ReadConfig = ReadConfig()
    search_deg: float = 3.0
    starts: int = 4
    pos_limit_mm: float = 40.0
    angle_limit_deg: float = 5.0
    sample_step_mm: float = 12.0
    #: 頼んだ時刻 (``time.monotonic``)。結果に、頼んでから読み終わるまでを載せる
    submitted_at: float = field(default_factory=time.monotonic)


def make_job(label: str, bgr: np.ndarray, cam: CameraModel, size: int,
             downscale: float = 2.0, **kw) -> OverviewJob:
    """全画素の画像と、全画素での姿勢の初期値から頼みを作る (親のプロセスで縮める)。"""
    if downscale != 1.0:
        bgr = cv2.resize(bgr, None, fx=1.0 / downscale, fy=1.0 / downscale,
                         interpolation=cv2.INTER_AREA)
        cam = cam.scaled(1.0 / downscale)
    return OverviewJob(label=label, bgr=bgr, cam=cam, size=size, **kw)


def read_overview(job: OverviewJob) -> dict:
    """1 枚を読む (子のプロセスで呼ばれる。同じプロセスで呼んでもよい)。

    戻り値: ``label``、``rows`` (確かめを通らなければ全部 ``UNKNOWN``)、``raw`` (確かめの
    前の読み、記録と重ね描き用)、``check``、
    合わせた姿勢 ``cam``、読みにかかった時間 ``read_s``、頼んでからの時間 ``latency_s``。
    """
    t0 = time.monotonic()
    cam, info = refine_pose(job.bgr, job.cam, blind_targets(job.size), near_m=1e9,
                            search_deg=job.search_deg, starts=job.starts,
                            pos_limit_mm=job.pos_limit_mm, sample_step_mm=job.sample_step_mm,
                            angle_limit_deg=job.angle_limit_deg)
    rows = read_walls(job.bgr, cam, job.size, job.config, maybe_white=job.white)
    chk = check_known(rows, job.config, job.known)
    used = usable_readings(rows, job.config, job.known)
    t1 = time.monotonic()
    return {"label": job.label, "rows": used, "raw": rows, "check": chk, "cam": cam, "fit": info,
            "read_s": t1 - t0, "latency_s": t1 - job.submitted_at}


def _init_child(nice: int, threads: int) -> None:
    """子のプロセスの準備: 優先度を下げ、OpenCV を 1 スレッドにする。"""
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
    cv2.setNumThreads(threads)


def _ping() -> int:
    return os.getpid()


class OverviewWorker:
    """俯瞰の画像を、別のプロセスで読む。

    ::

        worker = OverviewWorker(workers=2)
        worker.warm_up()                       # 走る前に子を起こしておく
        worker.submit(make_job("north", bgr, cam, 16))
        ...
        for result in worker.poll():           # 制御のループから、待たずに
            explorer.observe_overview(merge_readings([result["rows"]]))

    ``workers`` は同時に読む枚数。Pi 5 は 4 コアで、1 つは制御のループと下向きの
    カメラに残すこと (2026-12-19 の測定は docs/claude/overview-camera.md)。
    """

    def __init__(self, workers: int = 2, nice: int = 10, threads: int = 1,
                 executor: ProcessPoolExecutor | None = None) -> None:
        self.workers = workers
        self._pool = executor or ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"),
            initializer=_init_child, initargs=(nice, threads))
        self._pending: list[Future] = []

    def warm_up(self, timeout: float = 30.0) -> None:
        """子のプロセスを全部起こして、import を済ませておく (``spawn`` は 1〜2 s かかる)。"""
        futs = [self._pool.submit(_ping) for _ in range(self.workers)]
        for f in futs:
            f.result(timeout=timeout)

    def submit(self, job: OverviewJob) -> None:
        self._pending.append(self._pool.submit(read_overview, job))

    @property
    def pending(self) -> int:
        """まだ読み終わっていない枚数。"""
        return len(self._pending)

    def poll(self) -> list[dict]:
        """読み終わった分を返す (待たない)。子で例外が出た枚は ``error`` に入れて返す。"""
        done = [f for f in self._pending if f.done()]
        self._pending = [f for f in self._pending if not f.done()]
        out = []
        for f in done:
            exc = f.exception()
            out.append({"error": repr(exc)} if exc else f.result())
        return out

    def wait(self, timeout: float | None = None) -> list[dict]:
        """全部読み終わるまで待って返す (試験と off-Pi の道具用。走行中に呼ばないこと)。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        out = []
        while self._pending:
            out += self.poll()
            if deadline is not None and time.monotonic() > deadline:
                break
            time.sleep(0.02)
        return out + self.poll()

    def close(self) -> None:
        """子のプロセスを止める (読みかけは捨てる)。"""
        for f in self._pending:
            f.cancel()
        self._pending = []
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "OverviewWorker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
