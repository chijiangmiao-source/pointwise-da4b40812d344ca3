# -*- coding: utf-8 -*-
"""文件卡与相机模拟器。

- :class:`FileCard` 实现题述卡端口：两个 512 字节控制扇区、八个 4096 字节
  数据页、半页读写、行缓冲借出（``with card.buffer() as buf``）。
- :class:`SimCamera` 实现相机端口：每通道一张在曝曝光，独立写线程逐半页
  落盘；强停采集进程（模拟器与卡在另一进程）后写线程仍会把后半行写完。
- 所有写入都经过可选的暂停钩子，演示用它制造“只写完前半行”的真实停顿。
"""
from __future__ import annotations

import os
import threading
import time

PAGE_SIZE = 4096
HALF_SIZE = 2048
N_PAGES = 8
N_SECTORS = 2
SECTOR_SIZE = 512


class BufferMeter:
    """按两卡同时在借的字节总数统计峰值（供跨进程代理共享）。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._current = 0
        self._peak = 0

    def acquire(self, size: int) -> None:
        with self._cond:
            self._current += size
            if self._current > self._peak:
                self._peak = self._current
            self._cond.notify_all()

    def release(self, size: int) -> None:
        with self._cond:
            self._current -= size
            self._cond.notify_all()

    def wait_below(self, limit: int, timeout: float = 30.0) -> bool:
        end = time.monotonic() + timeout
        with self._cond:
            while self._current >= limit:
                remain = end - time.monotonic()
                if remain <= 0:
                    return False
                self._cond.wait(remain)
        return True

    def peak(self) -> int:
        with self._cond:
            return self._peak

    def current(self) -> int:
        with self._cond:
            return self._current

    def reset(self) -> None:
        with self._cond:
            self._current = 0
            self._peak = 0


class FileCard:
    """一张由普通文件支撑的采集卡。"""

    def __init__(self, directory: str, name: str, meter: BufferMeter | None = None) -> None:
        self.name = name
        self._dir = os.path.join(directory, f"card-{name}")
        os.makedirs(self._dir, exist_ok=True)
        self._pages_path = os.path.join(self._dir, "pages.bin")
        self._sec_paths = [
            os.path.join(self._dir, "sector0.bin"),
            os.path.join(self._dir, "sector1.bin"),
        ]
        self._lock = threading.RLock()
        self._page_locks = [threading.Lock() for _ in range(N_PAGES)]
        # 出厂全零
        if not os.path.exists(self._pages_path):
            with open(self._pages_path, "wb") as f:
                f.truncate(N_PAGES * PAGE_SIZE)
        for p in self._sec_paths:
            if not os.path.exists(p):
                with open(p, "wb") as f:
                    f.write(b"\x00" * SECTOR_SIZE)
        # 行缓冲池：每卡两个，每个 4096 字节
        self._pool = [bytearray(PAGE_SIZE) for _ in range(2)]
        self._pool_cond = threading.Condition()
        self._meter = meter
        self._pause_hook = None       # 相机半写暂停钩 callable(card_name, h)
        self._evac_hook = None        # 退卡搬片暂停钩 callable(card_name, h)

    # ---------- 暂停钩子 ----------
    def set_pause_hook(self, hook) -> None:
        self._pause_hook = hook

    def set_evac_hook(self, hook) -> None:
        self._evac_hook = hook

    def fire_evac_hook(self) -> None:
        """退卡搬片开始时在来源卡上显式触发一次暂停点。"""
        if self._evac_hook is not None:
            self._evac_hook(self.name, 0)

    # ---------- 控制扇区 ----------
    def sector(self, i: int) -> bytes:
        if i not in (0, 1):
            raise ValueError("扇区号必须是 0 或 1")
        with self._lock:
            with open(self._sec_paths[i], "rb") as f:
                return f.read(SECTOR_SIZE)

    def set_sector(self, i: int, data) -> None:
        if i not in (0, 1):
            raise ValueError("扇区号必须是 0 或 1")
        if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) != SECTOR_SIZE:
            raise ValueError("扇区数据必须恰好 512 字节")
        data = bytes(data)
        with self._lock:
            tmp = os.path.join(self._dir, f".sec{i}.tmp")
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._sec_paths[i])

    # ---------- 半页数据 ----------
    def _check(self, page: int, h: int) -> None:
        if not (0 <= page < N_PAGES):
            raise ValueError("页号必须在 0..7")
        if h not in (0, 1):
            raise ValueError("半页号必须是 0 或 1")

    def write_half(self, page: int, h: int, src) -> None:
        self._check(page, h)
        if not isinstance(src, (bytes, bytearray, memoryview)) or len(src) != HALF_SIZE:
            raise ValueError("半页缓冲必须恰好 2048 字节")
        if self._pause_hook is not None and h == 0:
            self._pause_hook(self.name, h)
        off = page * PAGE_SIZE + h * HALF_SIZE
        with self._page_locks[page]:
            with open(self._pages_path, "r+b") as f:
                f.seek(off)
                f.write(bytes(src))
                f.flush()
                os.fsync(f.fileno())

    def read_half(self, page: int, h: int, dst) -> None:
        """按卡端口契约把第 h 半页读入 dst（就地填充，无返回值）。"""
        self._check(page, h)
        if not isinstance(dst, (bytearray, memoryview)) or len(dst) != HALF_SIZE:
            raise ValueError("半页缓冲必须恰好 2048 字节")
        off = page * PAGE_SIZE + h * HALF_SIZE
        with self._page_locks[page]:
            with open(self._pages_path, "rb") as f:
                f.seek(off)
                chunk = f.read(HALF_SIZE)
        dst[:] = chunk

    def read_half_bytes(self, page: int, h: int) -> bytes:
        """供跨进程代理使用：直接返回半页字节。"""
        self._check(page, h)
        off = page * PAGE_SIZE + h * HALF_SIZE
        with self._page_locks[page]:
            with open(self._pages_path, "rb") as f:
                f.seek(off)
                return f.read(HALF_SIZE)

    def read_page_bytes(self, page: int) -> bytes:
        with self._page_locks[page]:
            with open(self._pages_path, "rb") as f:
                f.seek(page * PAGE_SIZE)
                return f.read(PAGE_SIZE)

    # ---------- 行缓冲借出 ----------
    def borrow_buffer(self) -> int:
        with self._pool_cond:
            while not self._pool:
                self._pool_cond.wait()
            token = len(self._pool) - 1
            self._pool.pop()
        if self._meter is not None:
            self._meter.acquire(PAGE_SIZE)
        return token

    def return_buffer(self, token: int) -> None:
        if self._meter is not None:
            self._meter.release(PAGE_SIZE)
        with self._pool_cond:
            if len(self._pool) < 2:
                self._pool.append(bytearray(PAGE_SIZE))
            self._pool_cond.notify_all()

    class _Loan:
        def __init__(self, card: "FileCard") -> None:
            self._card = card
            self._buf = bytearray(PAGE_SIZE)
            self._token = card.borrow_buffer()

        def __enter__(self):
            return self._buf

        def __exit__(self, *exc):
            self._card.return_buffer(self._token)
            return False

    def buffer(self) -> "FileCard._Loan":
        return FileCard._Loan(self)


class SimCamera:
    """相机模拟器：每通道一条在曝曝光，独立线程逐半页写卡。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        # lane -> dict(station, shot, card, page, done)
        self._lanes: dict = {}
        self._pause_hook = None
        self._black_shots: set = set()

    def set_pause_hook(self, hook) -> None:
        self._pause_hook = hook

    def mark_black(self, shot: int) -> None:
        self._black_shots.add(shot)

    def _pattern(self, shot: int, h: int) -> bytes:
        if shot in self._black_shots:
            return b"\x00" * HALF_SIZE
        # 确定性的伪随机像素，种子只取曝光号
        seed = (shot * 0x9E3779B97F4A7C15 + h * 0xC2B2AE3D27D4EB4F) & 0xFFFFFFFFFFFFFFFF
        out = bytearray(HALF_SIZE)
        state = seed or 0x123456789ABCDEF0
        for i in range(HALF_SIZE):
            state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            out[i] = (state >> 33) & 0xFF
        return bytes(out)

    def start(self, lane: int, station: int, shot: int, card, page: int) -> bool:
        with self._cond:
            if lane in self._lanes:
                return False
            record = {
                "station": station, "shot": shot, "card": card,
                "page": page, "done": False,
            }
            self._lanes[lane] = record
        t = threading.Thread(
            target=self._writer, args=(lane, record),
            name=f"camera-lane{lane}", daemon=True,
        )
        t.start()
        return True

    def _writer(self, lane: int, record: dict) -> None:
        card = record["card"]
        page = record["page"]
        shot = record["shot"]
        for h in (0, 1):
            if self._pause_hook is not None:
                cname = card.name if hasattr(card, "name") else str(card)
                self._pause_hook(lane, cname, h)
            chunk = self._pattern(shot, h)
            card.write_half(page, h, chunk)
        with self._cond:
            if self._lanes.get(lane) is record:
                record["done"] = True
                self._cond.notify_all()

    def status(self, lane: int):
        with self._cond:
            record = self._lanes.get(lane)
            if record is None:
                return None
            return (
                record["station"], record["shot"], record["card"],
                record["page"], record["done"],
            )

    def ack(self, lane: int, shot: int) -> None:
        with self._cond:
            record = self._lanes.get(lane)
            if record is not None and record["done"] and record["shot"] == shot:
                del self._lanes[lane]

    def wait_done(self, lane: int, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        with self._cond:
            while True:
                record = self._lanes.get(lane)
                if record is None:
                    return True
                if record["done"]:
                    return True
                remain = end - time.monotonic()
                if remain <= 0:
                    return False
                self._cond.wait(remain)
