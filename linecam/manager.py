# -*- coding: utf-8 -*-
"""多进程托管：文件卡与相机常驻宿主进程。

采集演示在子进程里打开 linecam；强停该子进程时，宿主进程里的相机写线程
仍按原地址把后半行写完——这正是题述“即使采集进程被强停，相机仍能向原
地址写完后半行”的可复跑故障模型。

每个数据目录一套常驻设备（卡、相机、计量器、暂停控制器），按目录绝对
路径在模块级注册表中寻址；两个服务器（正常卡组 / 空卡组）互不干扰。
"""
from __future__ import annotations

import os
import threading

from multiprocessing.managers import SyncManager

from .sim import BufferMeter, FileCard, SimCamera

AUTHKEY = b"linecam-demo-authkey"


class SimManager(SyncManager):
    pass


class PauseController:
    """暂停控制：可分别卡住相机半写和退卡搬片的前半页写入。"""

    def __init__(self) -> None:
        self._gate = threading.Event()
        self._gate.set()            # 非暂停状态
        self._blocked = 0
        self._lock = threading.Lock()
        self.pause_camera = False
        self.pause_evacuation = False

    def pause(self) -> None:
        self._gate.clear()

    def resume(self) -> None:
        self._gate.set()

    def wait_blocked(self, count: int = 1, timeout: float = 10.0) -> bool:
        import time
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if self._blocked >= count:
                    return True
            time.sleep(0.01)
        return False

    def blocked(self) -> int:
        with self._lock:
            return self._blocked

    def reset_blocked(self) -> None:
        with self._lock:
            self._blocked = 0

    def set_pause_camera(self, value: bool) -> None:
        self.pause_camera = bool(value)
        if value:
            self._gate.clear()

    def set_pause_evacuation(self, value: bool) -> None:
        self.pause_evacuation = bool(value)
        if value:
            self._gate.clear()

    def _hook(self, kind: str, *args) -> None:
        if kind == "camera":
            lane, _card_name, h = args
            if self.pause_camera and h == 0:
                with self._lock:
                    self._blocked += 1
                self._gate.wait()
        elif kind == "card":
            card_name, h = args
            if self.pause_evacuation and h == 0:
                with self._lock:
                    self._blocked += 1
                self._gate.wait()


# 数据目录绝对路径 -> 常驻设备集合
_REGISTRY: dict = {}
_REGISTRY_LOCK = threading.Lock()


class ManagerCamera:
    """宿主进程内的相机：对外只收发卡名，内部映射到文件卡对象。"""

    def __init__(self, cards: dict, pauser: PauseController) -> None:
        self._cam = SimCamera()
        self._cards = cards
        self._cam.set_pause_hook(
            lambda lane, cname, h, pc=pauser: pc._hook("camera", lane, cname, h)
        )

    def start(self, lane, station, shot, card_name, page) -> bool:
        return self._cam.start(lane, station, shot, self._cards[card_name], page)

    def status(self, lane):
        r = self._cam.status(lane)
        if r is None:
            return None
        station, shot, card, page, done = r
        return station, shot, card.name, page, done

    def ack(self, lane, shot) -> None:
        self._cam.ack(lane, shot)

    def mark_black(self, shot) -> None:
        self._cam.mark_black(shot)

    def wait_done(self, lane, timeout=10.0) -> bool:
        return self._cam.wait_done(lane, timeout)


def _init_server(directory: str, card_names) -> None:
    """在宿主进程内构造一套常驻设备（同目录只构造一次）。"""
    directory = os.path.abspath(directory)
    with _REGISTRY_LOCK:
        if directory in _REGISTRY:
            return
        os.makedirs(directory, exist_ok=True)
        meter = BufferMeter()
        pauser = PauseController()
        cards = {}
        for name in card_names:
            card = FileCard(directory, name, meter)
            # 卡自身只挂退卡搬片暂停钩；相机半写由 ManagerCamera 的钩拦截
            card.set_evac_hook(
                lambda cname, h, pc=pauser: pc._hook("card", cname, h)
            )
            cards[name] = card
        camera = ManagerCamera(cards, pauser)
        _REGISTRY[directory] = {
            "meter": meter,
            "pauser": pauser,
            "camera": camera,
            "cards": cards,
        }


# ---- 经 SyncManager 暴露的工厂函数，全部带数据目录参数显式寻址 ----
def setup_server(directory: str, card_names=("A", "B")) -> None:
    _init_server(directory, tuple(card_names))


def get_meter(directory: str) -> BufferMeter:
    return _REGISTRY[os.path.abspath(directory)]["meter"]


def get_camera(directory: str) -> ManagerCamera:
    return _REGISTRY[os.path.abspath(directory)]["camera"]


def get_pauser(directory: str) -> PauseController:
    return _REGISTRY[os.path.abspath(directory)]["pauser"]


def get_card(directory: str, name: str) -> FileCard:
    return _REGISTRY[os.path.abspath(directory)]["cards"][name]


SimManager.register("setup_server", setup_server)
SimManager.register("get_meter", get_meter)
SimManager.register("get_camera", get_camera)
SimManager.register("get_pauser", get_pauser)
SimManager.register("get_card", get_card)


def start_server(directory: str, card_names=("A", "B")):
    directory = os.path.abspath(directory)
    socket_path = os.path.join(directory, "manager.sock")
    os.makedirs(directory, exist_ok=True)
    if os.path.exists(socket_path):
        os.unlink(socket_path)
    manager = SimManager(address=socket_path, authkey=AUTHKEY)
    server = manager.get_server()
    _drop_unlink_finalizer(socket_path)
    threading.Thread(
        target=server.serve_forever, name="linecam-manager", daemon=True,
    ).start()
    # 常驻设备就在当前宿主进程：采集子进程被强停后，相机写线程仍存活。
    setup_server(directory, tuple(card_names))

    def _shutdown():
        # 停掉管理服务线程，再删套接字，避免终结器对已删套接字报错
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            if os.path.exists(socket_path):
                os.unlink(socket_path)
        except OSError:
            pass

    manager.shutdown = _shutdown
    return manager, socket_path


def connect_server(directory: str) -> SimManager:
    socket_path = os.path.join(os.path.abspath(directory), "manager.sock")
    manager = SimManager(address=socket_path, authkey=AUTHKEY)
    manager.connect()
    # 连接方（采集子进程）不拥有监听套接字：移除自动 unlink 终结器，
    # 避免子进程结束（含强停后的 atexit）删除宿主进程的 manager.sock。
    # 套接字生命周期只由 start_server 一方管理。
    _drop_unlink_finalizer(socket_path)
    return manager


def _drop_unlink_finalizer(socket_path: str) -> None:
    """删除 multiprocessing 为该 unix 套接字注册的自动 unlink 终结器。"""
    try:
        from multiprocessing.util import _finalizer_registry
        for key in list(_finalizer_registry):
            fin = _finalizer_registry[key]
            if getattr(fin, "_args", None) == (socket_path,):
                del _finalizer_registry[key]
    except Exception:
        pass


class RemoteCard:
    """把宿主进程代理出的文件卡适配成库要求的卡端口形态。"""

    def __init__(self, proxy, name: str) -> None:
        self._p = proxy
        self.name = name

    def sector(self, i: int) -> bytes:
        return self._p.sector(i)

    def set_sector(self, i: int, data) -> None:
        self._p.set_sector(i, bytes(data))

    def write_half(self, page: int, h: int, src) -> None:
        self._p.write_half(page, h, bytes(src))

    def read_half(self, page: int, h: int, dst) -> None:
        dst[:] = self._p.read_half_bytes(page, h)

    def set_evac_hook(self, hook) -> None:
        self._p.set_evac_hook(hook)

    def fire_evac_hook(self) -> None:
        self._p.fire_evac_hook()

    def buffer(self):
        return _RemoteLoan(self._p)


class RemoteCamera:
    """相机端口的跨进程适配器：start 把卡对象转成卡名，其余原样转发。"""

    def __init__(self, camera_proxy, directory: str) -> None:
        self._p = camera_proxy
        self._dir = os.path.abspath(directory)

    def start(self, lane, station, shot, card, page) -> bool:
        name = getattr(card, "name", card)
        return self._p.start(lane, station, shot, name, page)

    def status(self, lane):
        return self._p.status(lane)

    def ack(self, lane, shot) -> None:
        self._p.ack(lane, shot)

    def mark_black(self, shot) -> None:
        self._p.mark_black(shot)

    def wait_done(self, lane, timeout=10.0) -> bool:
        return self._p.wait_done(lane, timeout)


class _RemoteLoan:
    def __init__(self, proxy) -> None:
        self._p = proxy
        self._token = None
        self._buf = bytearray(4096)

    def __enter__(self):
        self._token = self._p.borrow_buffer()
        return self._buf

    def __exit__(self, *exc):
        self._p.return_buffer(self._token)
        return False
