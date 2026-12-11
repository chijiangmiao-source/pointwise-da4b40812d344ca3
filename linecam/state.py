# -*- coding: utf-8 -*-
"""linecam 持久状态块的编解码。

每张卡有两个 512 字节控制扇区，库把同一份状态块按全局递增序号交替写入
两个扇区（A/B 双份）。任一扇区在强停中写坏或写旧，重开时取序号最大且
CRC 校验通过的一份即可。状态块之外的卡空间（8 个数据页）只存放相机原图。

状态块布局（小端）::

    头部 20B: magic(4)=b"LCM1" seq(8) payload_len(2) crc32(4) 保留(2)
    载荷:
        version(1) flags(1) gen(2)
        lock_pid(8) lock_ms(8)              # 采集进程租约
        station[4]: shot(8) global_page(1)  # 四个工位当前保留片
        page_map[16]                        # 全局 16 页的 FREE/BUSY/DATA
        evac_card(1) target_card(1) phase(1) journal_count(1)
        journal[8]: from_page(1) to_page(1) shot(8) phase(1)
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

MAGIC = b"LCM1"
VERSION = 1
SECTOR_SIZE = 512
HEADER_SIZE = 20  # 18 字节定长头部 + 2 字节保留

N_STATIONS = 4
# 两张卡各 8 页，全局页号 = 卡序号 * 8 + 卡内页号
N_GLOBAL_PAGES = 16
MAX_JOURNAL = 8

# 页状态
PAGE_FREE = 0
PAGE_BUSY = 1   # 相机正在写或退卡搬运的暂存目标页
PAGE_DATA = 2   # 存放某工位当前保留片

# flags 位
FLAG_EVAC_ACTIVE = 0x01

# 退卡日志阶段
PHASE_COPY = 0       # 日志已登记，正在（或尚未完成）搬页
PHASE_COPIED = 1     # 目标页已落整幅，尚未提交工位指向
PHASE_COMMITTED = 2  # 已提交，重开时只需幂等收尾

NO_CARD = 255

_HEADER = struct.Struct("<4sQHI")          # magic, seq, payload_len, crc32
_STATION = struct.Struct("<QB")            # shot, global_page
_EVAC_HEAD = struct.Struct("<BBBB")        # evac, target, phase, count
_JOURNAL = struct.Struct("<BBQB")          # from, to, shot, phase

# 4(版本/标志/代) + 16(租约) + 36(工位) + 16(页图) + 4(退卡头) + 88(日志)
PAYLOAD_SIZE = 4 + 16 + N_STATIONS * 9 + N_GLOBAL_PAGES + 4 + MAX_JOURNAL * 11


@dataclass
class State:
    flags: int = 0
    gen: int = 0
    lock_pid: int = 0
    lock_ms: int = 0
    # 每项为 (shot, global_page)，shot==0 表示该工位无片
    stations: list = field(default_factory=lambda: [(0, 0)] * N_STATIONS)
    pagemap: bytearray = field(default_factory=lambda: bytearray(N_GLOBAL_PAGES))
    evac_card: int = NO_CARD
    target_card: int = NO_CARD
    evac_phase: int = 0
    # 每项为 (from_gpage, to_gpage, shot, phase)
    journal: list = field(default_factory=list)
    seq: int = 0


def fresh_state() -> State:
    return State()


def encode(state: State, seq: int) -> bytes:
    """把状态编码成一个 512 字节扇区内容。"""
    p = bytearray(PAYLOAD_SIZE)
    struct.pack_into("<BBH", p, 0, VERSION, state.flags, state.gen)
    struct.pack_into("<qq", p, 4, state.lock_pid, state.lock_ms)
    off = 20
    for shot, gpage in state.stations:
        _STATION.pack_into(p, off, shot, gpage)
        off += 9
    p[off:off + N_GLOBAL_PAGES] = bytes(state.pagemap)
    off += N_GLOBAL_PAGES
    _EVAC_HEAD.pack_into(
        p, off, state.evac_card, state.target_card,
        state.evac_phase, len(state.journal),
    )
    off += 4
    for from_p, to_p, shot, phase in state.journal:
        _JOURNAL.pack_into(p, off, from_p, to_p, shot, phase)
        off += 11
    crc = zlib.crc32(bytes(p)) & 0xFFFFFFFF
    block = _HEADER.pack(MAGIC, seq, len(p), crc) + b"\x00\x00" + bytes(p)
    return block + b"\x00" * (SECTOR_SIZE - len(block))


def decode(sector: bytes):
    """解析一个扇区；内容不是合法状态块时返回 None，否则返回 (seq, State)。"""
    if len(sector) < HEADER_SIZE or sector[:4] != MAGIC:
        return None
    _magic, seq, plen, crc = _HEADER.unpack(sector[:18])
    if HEADER_SIZE + plen > len(sector):
        return None
    payload = sector[HEADER_SIZE:HEADER_SIZE + plen]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        return None
    try:
        version, flags, gen = struct.unpack_from("<BBH", payload, 0)
        if version != VERSION:
            return None
        lock_pid, lock_ms = struct.unpack_from("<qq", payload, 4)
        off = 20
        stations = []
        for _ in range(N_STATIONS):
            shot, gpage = _STATION.unpack_from(payload, off)
            off += 9
            stations.append((shot, gpage))
        pagemap = bytearray(payload[off:off + N_GLOBAL_PAGES])
        off += N_GLOBAL_PAGES
        evac_card, target_card, evac_phase, count = _EVAC_HEAD.unpack_from(payload, off)
        off += 4
        if count > MAX_JOURNAL:
            return None
        journal = []
        for _ in range(count):
            from_p, to_p, shot, phase = _JOURNAL.unpack_from(payload, off)
            off += 11
            journal.append((from_p, to_p, shot, phase))
    except struct.error:
        return None
    st = State(
        flags=flags, gen=gen, lock_pid=lock_pid, lock_ms=lock_ms,
        stations=stations, pagemap=pagemap,
        evac_card=evac_card, target_card=target_card,
        evac_phase=evac_phase, journal=journal, seq=seq,
    )
    return seq, st
