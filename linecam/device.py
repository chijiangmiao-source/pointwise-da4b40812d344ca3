# -*- coding: utf-8 -*-
"""linecam 库核心：采集进程句柄。

设计要点
========
* 通道（lane）状态不落盘：相机本身保留在曝/完成项，重开时用
  ``camera.status`` 重建，已完成项在 ``ack`` 前一直可读、可重收。
* 收片顺序是“先落持久状态，再 ``camera.ack``”，因此收片途中被强停后，
  重开可以直接看到已收妥片，也可以再调一次 :meth:`Device.collect` 幂等办完。
* 每个工位只保留最大曝光号的一幅；较早曝光晚交时只释放通道、不顶掉新片。
* 退卡是可重办的日志机：先登记搬运日志再搬页，提交与日志更新都立刻落盘，
  任何时点强停后重开都能从日志继续同一次退卡。
"""
from __future__ import annotations

import os
import threading
import time

from . import state as st

VALID_CARDS = ("A", "B")
STALE_LEASE_MS = 2500          # 超过此时长没有心跳的租约视为死进程残留
HEARTBEAT_INTERVAL = 0.5       # 秒
WAIT_SLICE = 0.05              # 退卡等待在曝曝光的轮询片长
UINT64_MAX = (1 << 64) - 1


class LinecamError(Exception):
    """linecam 库基础异常。"""


class LinecamInUse(LinecamError):
    """同一组卡已被另一个采集进程打开。"""


class EvacuationAborted(LinecamError):
    """退卡在搬片暂停点被显式取消（演示用），未提交任何搬页。"""


# 空卡组没有任何持久空间，用进程内锁保证“每次只有一个采集进程”
_EMPTY_LOCK = threading.Lock()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _pid_alive(pid: int) -> bool:
    """同机判断 pid 是否仍是活进程；信号 0 不可用时按租约时间兜底。"""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # 进程存在，只是无权发信号
    except OSError:
        return True
    return True


def open(cards, camera):  # noqa: A001 - 题面指定入口名
    """打开一组在场卡与同一台相机，返回 :class:`Device`。"""
    return Device(cards, camera)


class Device:
    def __init__(self, cards: dict, camera) -> None:
        if not isinstance(cards, dict):
            raise ValueError("cards 必须是以 'A'/'B' 为键的字典")
        for name in cards:
            if name not in VALID_CARDS:
                raise ValueError("卡名只能是 'A' 或 'B'")
        if camera is None:
            raise ValueError("必须提供同一台相机")
        self._cards = {name: cards[name] for name in sorted(cards)}
        self._camera = camera
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        # lane -> (station, shot, card_idx, local_page)
        self._slots: dict = {}
        self._closed = False
        self._seq = 0
        self._empty_held = False
        self._abort_evac = False

        if not self._cards:
            if not _EMPTY_LOCK.acquire(blocking=False):
                raise LinecamInUse("空卡组已被另一个采集进程打开")
            self._empty_held = True
            self._state = st.fresh_state()
        else:
            self._state = self._load_state()
            self._check_lease()
            self._reconcile_evacuation()
            self._take_lease()

        self._reconcile_camera()

        self._hb_stop = threading.Event()
        self._hb_thread = threading.Thread(
            target=self._heartbeat, name="linecam-heartbeat", daemon=True,
        )
        self._hb_thread.start()

    # ------------------------------------------------------------------ #
    # 打开 / 持久化 / 租约
    # ------------------------------------------------------------------ #
    def _card_index(self, card) -> int:
        # 远程相机适配层在 status 中只回发卡名字符串
        if isinstance(card, str) and card in self._cards:
            return VALID_CARDS.index(card)
        name = getattr(card, "name", None)
        if name is not None and name in self._cards:
            return VALID_CARDS.index(name)
        for idx, obj in enumerate(self._cards.values()):
            if obj is card:
                return idx
        raise LinecamError("相机返回了不在场卡")

    def _load_state(self) -> st.State:
        best = None
        for idx, card in enumerate(self._cards.values()):
            for sec in (0, 1):
                decoded = st.decode(card.sector(sec))
                if decoded is None:
                    continue
                seq, candidate = decoded
                if best is None or seq > best[0]:
                    best = (seq, candidate)
        if best is None:
            return st.fresh_state()
        self._seq = best[0]
        return best[1]

    def _check_lease(self) -> None:
        s = self._state
        if not s.lock_pid:
            return
        age_ms = _now_ms() - s.lock_ms
        if age_ms >= STALE_LEASE_MS:
            return  # 心跳超时：旧进程要么已死，要么失去了续约能力
        # 租约尚新：同机上若该 pid 已不存在（如被 SIGKILL），可直接接管
        if not _pid_alive(s.lock_pid):
            return
        raise LinecamInUse(
            f"卡仍被进程 {s.lock_pid} 占用（租约未过期）"
        )

    def _take_lease(self) -> None:
        s = self._state
        s.lock_pid = os.getpid()
        s.lock_ms = _now_ms()
        self._persist_locked()

    def _heartbeat(self) -> None:
        while not self._hb_stop.wait(HEARTBEAT_INTERVAL):
            with self._lock:
                if self._closed or not self._cards:
                    return
                self._state.lock_ms = _now_ms()
                self._persist_locked()

    def _persist_locked(self) -> None:
        if not self._cards:
            return
        self._seq += 1
        block = st.encode(self._state, self._seq)
        sector_idx = self._seq % 2
        for card in self._cards.values():
            card.set_sector(sector_idx, block)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._hb_stop.set()
            if self._cards:
                self._state.lock_pid = 0
                self._state.lock_ms = 0
                self._persist_locked()
            elif self._empty_held:
                _EMPTY_LOCK.release()
                self._empty_held = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------------ #
    # 重开对账
    # ------------------------------------------------------------------ #
    def _reconcile_camera(self) -> None:
        """相机端口是通道状态的权威来源，重开后据此重建在曝表。"""
        for lane in (0, 1):
            status = self._camera.status(lane)
            if status is None:
                continue
            station, shot, card, page, _done = status
            cidx = self._card_index(card)
            gpage = cidx * 8 + page
            self._state.pagemap[gpage] = st.PAGE_BUSY
            self._slots[lane] = (station, shot, cidx, page)

    def _reconcile_evacuation(self) -> None:
        """重开时把已落盘待提交（phase 2）的搬运日志先幂等收尾。"""
        s = self._state
        if not (s.flags & st.FLAG_EVAC_ACTIVE):
            return
        if s.evac_card not in self._present_indices():
            # 留卡单卡重开：退卡此前已办完，清掉残留标志与日志
            s.flags = 0
            s.evac_card = st.NO_CARD
            s.target_card = st.NO_CARD
            s.journal = []
            self._persist_locked()
            return
        remaining = []
        for entry in s.journal:
            from_p, to_p, shot, phase = entry
            if phase == st.PHASE_COPIED:
                self._commit_move_locked(from_p, to_p, shot)
            else:
                remaining.append(entry)
        s.journal = remaining
        self._persist_locked()

    def _present_indices(self) -> set:
        return {VALID_CARDS.index(name) for name in self._cards}

    # ------------------------------------------------------------------ #
    # 页分配
    # ------------------------------------------------------------------ #
    def _alloc_page_locked(self):
        """选一张在场卡上的 FREE 页。

        非退卡时优先选择当前已占用页最少的卡，使四工位的存活片自然分布在
        两张卡上（否则反复复用低位页会把数据全挤到一张卡，退卡无片可搬）；
        同负载时按卡序稳定选择。退卡期间只从留卡分配。
        """
        s = self._state
        present = sorted(self._present_indices())
        if not present:
            return None
        if s.flags & st.FLAG_EVAC_ACTIVE:
            order = [s.target_card]
        else:
            def load(cidx):
                base = cidx * 8
                return sum(1 for g in range(base, base + 8)
                           if s.pagemap[g] != st.PAGE_FREE)

            order = sorted(present, key=lambda c: (load(c), c))
        for cidx in order:
            if cidx not in present:
                continue
            for local in range(8):
                g = cidx * 8 + local
                if s.pagemap[g] == st.PAGE_FREE:
                    return cidx, local, g
        return None

    # ------------------------------------------------------------------ #
    # arm / collect / read
    # ------------------------------------------------------------------ #
    def arm(self, lane: int, station: int, shot: int) -> bool:
        if lane not in (0, 1):
            raise ValueError("通道号必须是 0 或 1")
        if not (0 <= station <= 3):
            raise ValueError("工位号必须在 0..3")
        if not isinstance(shot, int) or shot <= 0 or shot > UINT64_MAX:
            raise ValueError("曝光号必须是唯一的正 64 位无符号整数")
        with self._lock:
            if self._closed:
                raise LinecamError("设备句柄已关闭")
            if lane in self._slots:
                return False  # 通道忙，原曝光保留
            allocated = self._alloc_page_locked()
            if allocated is None:
                return False  # 没有可用数据页，通道状态未变
            cidx, local, gpage = allocated
            card = self._cards[VALID_CARDS[cidx]]
            ok = self._camera.start(lane, station, shot, card, local)
            if not ok:
                # 相机认为通道忙：页保持 FREE，原曝光不动
                return False
            self._state.pagemap[gpage] = st.PAGE_BUSY
            self._slots[lane] = (station, shot, cidx, local)
            return True

    def collect(self, lane: int) -> int | None:
        if lane not in (0, 1):
            raise ValueError("通道号必须是 0 或 1")
        with self._lock:
            if self._closed:
                raise LinecamError("设备句柄已关闭")
            status = self._camera.status(lane)
            if status is None:
                return None
            station, shot, card, page, done = status
            if not done:
                return None  # 尚未写完，通道仍占用
            cidx = self._card_index(card)
            gpage = cidx * 8 + page
            s = self._state
            old_shot, old_page = s.stations[station]
            if old_shot > shot:
                # 较早曝光晚交：收片并释放通道，但工位保留更新的一幅
                s.pagemap[gpage] = st.PAGE_FREE
            else:
                if old_shot:
                    s.pagemap[old_page] = st.PAGE_FREE
                s.stations[station] = (shot, gpage)
                s.pagemap[gpage] = st.PAGE_DATA
            # 先落盘，再 ack：强停夹在中间时重开可幂等重收
            self._persist_locked()
            self._camera.ack(lane, shot)
            self._slots.pop(lane, None)
            self._cond.notify_all()
            return shot

    def read(self, stations) -> list:
        if not isinstance(stations, (list, tuple)):
            raise ValueError("stations 必须是工位号列表")
        wanted = list(stations)
        for station in wanted:
            if not isinstance(station, int) or not (0 <= station <= 3):
                raise ValueError("工位号必须在 0..3")
        with self._lock:
            if self._closed:
                raise LinecamError("设备句柄已关闭")
            # 整组先在同一时点取快照
            snapshots = [self._state.stations[s] for s in wanted]
            result = []
            for shot, gpage in snapshots:
                if not shot:
                    result.append(None)
                    continue
                cidx, local = divmod(gpage, 8)
                card = self._cards[VALID_CARDS[cidx]]
                raw = self._read_page_locked(card, local)
                result.append((shot, raw, _centroid(raw)))
            return result

    @staticmethod
    def _read_page_locked(card, local: int) -> bytes:
        buf = bytearray(4096)
        card.read_half(local, 0, memoryview(buf)[0:2048])
        card.read_half(local, 1, memoryview(buf)[2048:4096])
        return bytes(buf)

    # ------------------------------------------------------------------ #
    # 退卡
    # ------------------------------------------------------------------ #
    def evacuate(self, card_name: str) -> None:
        if card_name not in VALID_CARDS:
            raise ValueError("卡名只能是 'A' 或 'B'")
        with self._lock:
            if self._closed:
                raise LinecamError("设备句柄已关闭")
            if card_name not in self._cards:
                raise ValueError(f"卡 {card_name} 不在场")
            if len(self._cards) < 2:
                raise ValueError("只剩一张卡时无卡可承接，不能退卡")
            s = self._state
            evac_idx = VALID_CARDS.index(card_name)
            self._abort_evac = False
            if s.flags & st.FLAG_EVAC_ACTIVE:
                if s.evac_card != evac_idx:
                    raise ValueError("一次只能退一张卡，另一次退卡尚未办完")
                # 重办同一次退卡：继续往下走日志流程
            else:
                others = [i for i in self._present_indices() if i != evac_idx]
                s.flags |= st.FLAG_EVAC_ACTIVE
                s.evac_card = evac_idx
                s.target_card = others[0]
                s.evac_phase = st.PHASE_COPY
                s.journal = []
                self._persist_locked()

            self._wait_inflight_locked(evac_idx)

            # 先把残留日志办完（强停重开场景），再扫描剩余工位片
            while True:
                progressed = False
                for entry in list(s.journal):
                    from_p, to_p, shot, phase = entry
                    if phase == st.PHASE_COPY:
                        self._redo_copy_locked(from_p, to_p)
                        entry_idx = s.journal.index(entry)
                        s.journal[entry_idx] = (from_p, to_p, shot, st.PHASE_COPIED)
                        self._persist_locked()
                    self._commit_move_locked(from_p, to_p, shot)
                    s.journal = [e for e in s.journal if e[0] != from_p]
                    self._persist_locked()
                    progressed = True
                if progressed:
                    continue

                moved = self._move_one_station_page_locked(evac_idx)
                if not moved:
                    break

            self._finalize_evacuation_locked(evac_idx)

    def _wait_inflight_locked(self, evac_idx: int) -> None:
        while any(cidx == evac_idx for _st, _sh, cidx, _pg in self._slots.values()):
            self._cond.wait(WAIT_SLICE)

    def abort_evacuation(self) -> None:
        """请求取消当前退卡（演示主动中止用）。

        置位取消标志后，正在暂停点的退卡线程在恢复时、落任何半页之前抛出
        :class:`EvacuationAborted`；本方法随后回滚未落定的搬运并清掉退卡
        标志，工位片全部保留在退出来源卡的原地址。
        """
        with self._lock:
            if not (self._state.flags & st.FLAG_EVAC_ACTIVE):
                return
            self._abort_evac = True
            self._rollback_evacuation_locked()

    def _rollback_evacuation_locked(self) -> None:
        s = self._state
        for from_p, to_p, shot, _phase in list(s.journal):
            s.pagemap[to_p] = st.PAGE_FREE
            for _station, (cur_shot, cur_page) in enumerate(s.stations):
                if cur_shot == shot and cur_page == from_p:
                    s.pagemap[from_p] = st.PAGE_DATA
        s.journal = []
        for g in range(len(s.pagemap)):
            if s.pagemap[g] == st.PAGE_BUSY:
                s.pagemap[g] = st.PAGE_FREE
        s.flags = 0
        s.evac_card = st.NO_CARD
        s.target_card = st.NO_CARD
        s.evac_phase = 0
        self._persist_locked()
        self._cond.notify_all()

    def _move_one_station_page_locked(self, evac_idx: int) -> bool:
        s = self._state
        for station, (shot, gpage) in enumerate(s.stations):
            if not shot or gpage // 8 != evac_idx:
                continue
            allocated = self._alloc_page_locked()
            if allocated is None:
                # 留卡暂时没有空页：等其它通道收片释放后再试
                self._cond.wait(WAIT_SLICE)
                return True
            _cidx, _local, to_g = allocated
            from_local = gpage % 8
            to_local = to_g % 8
            s.pagemap[to_g] = st.PAGE_BUSY
            s.journal.append((gpage, to_g, shot, st.PHASE_COPY))
            self._persist_locked()
            self._copy_page_locked(evac_idx, from_local, s.target_card, to_local)
            # 复制完成、目标页已落稳：升级日志阶段
            for i, (fp, tp, sh, ph) in enumerate(s.journal):
                if fp == gpage and tp == to_g and sh == shot:
                    s.journal[i] = (fp, tp, sh, st.PHASE_COPIED)
            self._persist_locked()
            self._commit_move_locked(gpage, to_g, shot)
            s.journal = [e for e in s.journal if e[0] != gpage]
            self._persist_locked()
            return True
        return False

    def _redo_copy_locked(self, from_g: int, to_g: int) -> None:
        s = self._state
        self._copy_page_locked(
            s.evac_card, from_g % 8, s.target_card, to_g % 8,
        )

    def _copy_page_locked(self, from_cidx: int, from_local: int,
                          to_cidx: int, to_local: int) -> None:
        """整幅搬页：只借一个 4096 行缓冲，慢 IO 在设备锁外进行。"""
        from_card = self._cards[VALID_CARDS[from_cidx]]
        to_card = self._cards[VALID_CARDS[to_cidx]]
        self._lock.release()
        try:
            # 从退出来源卡借行缓冲：全程只借一个 4096 字节缓冲。
            # 借缓冲后、落任何半页前，在来源卡上触发“搬片只落稳前半页”
            # 暂停点；暂停期间设备锁已释放，另一闲通道不受阻。
            with from_card.buffer() as buf:
                if hasattr(from_card, "fire_evac_hook"):
                    from_card.fire_evac_hook()
                # 暂停点恢复后、落任何半页前检查取消标志
                if self._abort_evac:
                    raise EvacuationAborted("退卡在搬片暂停点被取消")
                view = memoryview(buf)
                from_card.read_half(from_local, 0, view[0:2048])
                to_card.write_half(to_local, 0, view[0:2048])
                from_card.read_half(from_local, 1, view[2048:4096])
                to_card.write_half(to_local, 1, view[2048:4096])
        finally:
            self._lock.acquire()

    def _commit_move_locked(self, from_g: int, to_g: int, shot: int) -> None:
        """幂等提交一次搬页；重办（含强停重开）不会误伤存活页。"""
        s = self._state
        for station, (cur_shot, cur_page) in enumerate(s.stations):
            if cur_shot != shot:
                continue
            if cur_page == from_g:
                s.stations[station] = (shot, to_g)
                s.pagemap[to_g] = st.PAGE_DATA
                break
            if cur_page == to_g:
                # 上次已经提交过，这次只是清理残留日志
                s.pagemap[to_g] = st.PAGE_DATA
                break
        else:
            # 工位已被更新的曝光顶替，搬运结果不再需要
            s.pagemap[to_g] = st.PAGE_FREE
        s.pagemap[from_g] = st.PAGE_FREE

    def _finalize_evacuation_locked(self, evac_idx: int) -> None:
        s = self._state
        evac_name = VALID_CARDS[evac_idx]
        evac_card = self._cards[evac_name]
        # 防御性释放该卡上残留的暂存页（工位片已全部搬走）
        for local in range(8):
            g = evac_idx * 8 + local
            if s.pagemap[g] == st.PAGE_BUSY:
                s.pagemap[g] = st.PAGE_FREE
        s.flags = 0
        s.evac_card = st.NO_CARD
        s.target_card = st.NO_CARD
        s.evac_phase = 0
        s.journal = []
        del self._cards[evac_name]
        # 出厂全零：此后该卡再插入时不携带任何旧状态
        evac_card.set_sector(0, b"\x00" * 512)
        evac_card.set_sector(1, b"\x00" * 512)
        self._persist_locked()
        self._cond.notify_all()


def _centroid(raw: bytes):
    total = 0
    weighted = 0
    for i, value in enumerate(raw):
        total += value
        weighted += i * value
    if total == 0:
        return None
    return weighted // total
