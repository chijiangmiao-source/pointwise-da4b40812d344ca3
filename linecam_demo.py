# -*- coding: utf-8 -*-
"""python3 -m linecam_demo

在文件卡上完整演示：
  1. 相机只写完前半行时强停采集子进程，相机在原地址补完后半行，
     重开后另一通道继续拍（曝光号 42），第 41 幅照常收妥，不串片；
  2. 四工位补齐、较早曝光晚交仍可收片并释放通道；
  3. 退卡搬片只落稳前半页而暂停期间，另一闲通道正常完成曝光、收片、
     成组读取；
  4. 退卡途中强停，两卡原位重开重办同一次退卡；
  5. 单用留卡重开，读回全部工位已收妥结果（曝光号、原样摘要、重心）；
  6. 空卡组四个工位均无片；并打印实测行缓冲峰值（<=8192 字节）。
"""
from __future__ import annotations

import multiprocessing
import os
import shutil
import sys
import tempfile
import time

from linecam.manager import (
    RemoteCamera, RemoteCard, connect_server, start_server,
)


def _wait(predicate, what: str, timeout: float = 15.0):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        last = predicate()
        if last:
            return last
        time.sleep(0.02)
    raise RuntimeError(f"等待超时：{what}（last={last!r}）")


def _summary(raw: bytes) -> str:
    return f"len={len(raw)} crc32={__import__('zlib').crc32(raw) & 0xffffffff:08x} head={raw[:4].hex()}"


# --------------------------------------------------------------------- #
# 各采集子进程的工作函数（均在子进程中运行，可被强停）
# --------------------------------------------------------------------- #
def worker_stage1(addr_dir: str, outq) -> None:
    """arm 41 后，相机卡在 41 的前半页；随后强停本进程。"""
    mgr = connect_server(addr_dir)
    camera = RemoteCamera(mgr.get_camera(addr_dir), addr_dir)
    pauser = mgr.get_pauser(addr_dir)
    cards = {"A": RemoteCard(mgr.get_card(addr_dir, "A"), "A"),
             "B": RemoteCard(mgr.get_card(addr_dir, "B"), "B")}
    import linecam
    dev = linecam.open(cards, camera)
    pauser.set_pause_camera(True)
    ok = dev.arm(0, 0, 41)
    outq.put(("arm41", ok))
    _wait(lambda: pauser.blocked() >= 1, "41 前半页写入被暂停")
    # 此时 41 只落了前半页（write_half 钩在写入前阻塞）
    outq.put(("paused", camera.status(0)))
    outq.put(("ready_to_kill", os.getpid()))
    time.sleep(60)        # 等待主进程 SIGKILL
    dev.close()


def worker_stage2(addr_dir: str, outq) -> None:
    """重开：收妥 41，再在另一通道拍 42，验证不串片。"""
    import linecam
    mgr = connect_server(addr_dir)
    camera = RemoteCamera(mgr.get_camera(addr_dir), addr_dir)
    pauser = mgr.get_pauser(addr_dir)
    cards = {"A": RemoteCard(mgr.get_card(addr_dir, "A"), "A"),
             "B": RemoteCard(mgr.get_card(addr_dir, "B"), "B")}
    dev = linecam.open(cards, camera)
    status41 = camera.status(0)
    outq.put(("status41", status41))
    # 42 走另一通道，与 41 并存
    ok42 = dev.arm(1, 1, 42)
    outq.put(("arm42", ok42))
    _wait(lambda: (camera.status(1) or [None, None, None, None, False])[4] is True,
          "42 全幅落盘")
    # 41 的相机写线程在管理进程中已把后半行补完
    _wait(lambda: camera.status(0) is not None and camera.status(0)[4] is True,
          "41 后半行补完")
    shot41 = dev.collect(0)
    shot42 = dev.collect(1)
    outq.put(("collected", shot41, shot42))
    rows = dev.read([0, 1])
    outq.put(("read41_42", [(r[0], _summary(r[1]), r[2]) if r else None for r in rows]))
    # 空闲通道返回 None
    outq.put(("collect_idle", dev.collect(0)))
    dev.close()
    outq.put(("done2", True))


def worker_stage3(addr_dir: str, outq) -> None:
    """补齐四工位 + 早曝光晚交 + 退卡暂停期间闲通道继续工作。"""
    import linecam
    mgr = connect_server(addr_dir)
    camera = RemoteCamera(mgr.get_camera(addr_dir), addr_dir)
    pauser = mgr.get_pauser(addr_dir)
    cards = {"A": RemoteCard(mgr.get_card(addr_dir, "A"), "A"),
             "B": RemoteCard(mgr.get_card(addr_dir, "B"), "B")}
    dev = linecam.open(cards, camera)

    def arm_wait(lane, station, shot):
        assert dev.arm(lane, station, shot), f"arm {shot} 失败"
        _wait(lambda: camera.status(lane) is not None and camera.status(lane)[4],
              f"shot {shot} 落盘")
        assert dev.collect(lane) == shot

    # 工位 2、3 补齐（工位 0、1 已有 41、42）
    arm_wait(0, 2, 43)
    arm_wait(1, 3, 44)
    # 较早曝光晚交：先把 50 拍到工位 2 并收妥，再让 45 晚交
    arm_wait(0, 2, 50)
    arm_wait(1, 2, 45)
    outq.put(("station2_keeps", dev.read([2])[0][0]))

    # 让相机拍一张全黑片，展示重心 None
    camera.mark_black(51)
    arm_wait(0, 3, 51)
    outq.put(("black_centroid", dev.read([3])[0][2]))

    # 开始退卡 B，搬片在前半页暂停
    outq.put(("pages_before_evac",
              [dev._state.stations[s][1] for s in range(4)]))
    pauser.reset_blocked()
    pauser.set_pause_evacuation(True)
    result = {}

    def do_evacuate():
        result["done"] = False
        try:
            dev.evacuate("B")
            result["done"] = True
        except Exception as exc:  # 演示主动放弃时记录
            result["error"] = repr(exc)

    t = __import__("threading").Thread(target=do_evacuate, daemon=True)
    t.start()
    _wait(lambda: pauser.blocked() >= 1 or result.get("done"), "退卡搬片暂停")
    outq.put(("evac_blocked", pauser.blocked()))

    # 暂停期间，闲通道仍可完整走 arm -> 写完 -> collect -> 成组读取
    assert dev.arm(1, 0, 52), "暂停期间 arm 52 失败"
    _wait(lambda: camera.status(1) is not None and camera.status(1)[4], "52 落盘")
    got52 = dev.collect(1)
    outq.put(("collect_during_evac_pause", got52))
    paused_rows = dev.read([0, 1, 2, 3, 0])
    outq.put(("read_during_pause", [r[0] if r else None for r in paused_rows]))

    # 本阶段只验证“暂停期间闲通道不受阻”，随后在仍暂停时请求取消，
    # 再放行：退卡线程在落任何半页之前中止，工位片全部留在 B 卡原位，
    # 供阶段 4/5 重新发起一次可被强停中断的完整退卡。
    dev.abort_evacuation()
    pauser.set_pause_evacuation(False)
    pauser.resume()
    t.join(timeout=10)
    assert not result.get("done"), "退卡应已被取消而非完成"
    rows = dev.read([0, 1, 2, 3])
    outq.put(("after_abort", [(r[0], r[2]) for r in rows]))
    outq.put(("pages_after_abort",
              [dev._state.stations[s][1] for s in range(4)]))
    outq.put(("meter_in_child", mgr.get_meter(addr_dir).peak(),
              mgr.get_meter(addr_dir).current()))
    dev.close()
    outq.put(("done3", True))


def worker_stage4(addr_dir: str, outq) -> None:
    """重开两卡再次退卡，途中强停。"""
    import linecam
    mgr = connect_server(addr_dir)
    pauser = mgr.get_pauser(addr_dir)
    cards = {"A": RemoteCard(mgr.get_card(addr_dir, "A"), "A"),
             "B": RemoteCard(mgr.get_card(addr_dir, "B"), "B")}
    dev = linecam.open(cards, RemoteCamera(mgr.get_camera(addr_dir), addr_dir))
    outq.put(("stage4_pages",
              [dev._state.stations[s][1] for s in range(4)]))
    pauser.reset_blocked()
    pauser.set_pause_evacuation(True)

    def do_evacuate():
        dev.evacuate("B")
        outq.put(("evac_finished_unexpectedly", True))

    t = __import__("threading").Thread(target=do_evacuate, daemon=True)
    t.start()
    _wait(lambda: pauser.blocked() >= 1, "重办退卡时搬片暂停")
    outq.put(("ready_to_kill", os.getpid()))
    time.sleep(60)


def worker_stage5(addr_dir: str, outq) -> None:
    """两卡原位重开，重办同一次退卡至完成。"""
    import linecam
    mgr = connect_server(addr_dir)
    pauser = mgr.get_pauser(addr_dir)
    pauser.set_pause_evacuation(False)
    pauser.resume()
    cards = {"A": RemoteCard(mgr.get_card(addr_dir, "A"), "A"),
             "B": RemoteCard(mgr.get_card(addr_dir, "B"), "B")}
    dev = linecam.open(cards, RemoteCamera(mgr.get_camera(addr_dir), addr_dir))
    dev.evacuate("B")
    rows = dev.read([0, 1, 2, 3])
    outq.put(("single_card_rows",
              [(r[0], _summary(r[1]), r[2]) for r in rows]))
    dev.close()
    outq.put(("done5", True))


def worker_stage6_single(addr_dir: str, outq) -> None:
    """单用留卡 A 重开（B 已拔走），读回全部工位。"""
    import linecam
    mgr = connect_server(addr_dir)
    cards = {"A": RemoteCard(mgr.get_card(addr_dir, "A"), "A")}
    dev = linecam.open(cards, RemoteCamera(mgr.get_camera(addr_dir), addr_dir))
    rows = dev.read([3, 2, 1, 0, 2])
    outq.put(("reopen_rows",
              [(r[0], _summary(r[1]), r[2]) if r else None for r in rows]))
    outq.put(("collect_idle", dev.collect(0), dev.collect(1)))
    dev.close()
    outq.put(("done6", True))


def worker_stage7_empty(addr_dir: str, outq) -> None:
    """空卡组：四个工位均无片。"""
    import linecam
    mgr = connect_server(addr_dir)
    dev = linecam.open({}, RemoteCamera(mgr.get_camera(addr_dir), addr_dir))
    outq.put(("empty_read", dev.read([0, 1, 2, 3])))
    outq.put(("empty_collect", dev.collect(0), dev.collect(1)))
    outq.put(("empty_arm", dev.arm(0, 0, 1)))
    dev.close()
    outq.put(("done7", True))


def _spawn(target, directory: str):
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=target, args=(directory, q), name=target.__name__)
    p.start()
    return p, q


def _drain(q, bucket: list) -> None:
    while not q.empty():
        bucket.append(q.get_nowait())


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="linecam-demo-")
    empty_dir = tempfile.mkdtemp(prefix="linecam-empty-")
    print(f"数据目录: {workdir}")
    print("=" * 72)

    # 管理进程常驻：文件卡 + 相机 + 缓冲计量 + 暂停控制
    server, sock = start_server(workdir, ("A", "B"))
    try:
        events: list = []

        # ---- 阶段 1：半写暂停 + 强停采集子进程 ----
        print("[1] 第 41 幅仅写完前半行时强停采集进程")
        p1, q1 = _spawn(worker_stage1, workdir)
        msg = q1.get(timeout=20)
        assert msg == ("arm41", True), msg
        msg = q1.get(timeout=20)
        print(f"    arm(0,0,41) -> True；暂停时相机状态: {msg[1]}")
        msg = q1.get(timeout=20)
        assert msg[0] == "ready_to_kill"
        p1.kill()
        p1.join(timeout=10)
        print(f"    采集子进程 pid={msg[1]} 已被 SIGKILL（exit={p1.exitcode}）")

        mgr = connect_server(workdir)
        pauser = mgr.get_pauser(workdir)
        camera = RemoteCamera(mgr.get_camera(workdir), workdir)
        pauser.set_pause_camera(False)
        pauser.resume()
        # 管理进程里的相机写线程补完后半行
        _wait(lambda: camera.status(0) is not None and camera.status(0)[4],
              "相机补完 41 后半行")
        print(f"    强停后相机在原地址补完后半行: status={camera.status(0)}")

        # ---- 阶段 2：重开，另一通道拍 42，两次交片都能收 ----
        print("[2] 接班员重开，另一通道拍第 42 幅，两次交片均收妥")
        p2, q2 = _spawn(worker_stage2, workdir)
        ev2 = []
        _wait(lambda: (_drain(q2, ev2), any(e[0] == "done2" for e in ev2))[1],
              "阶段 2 完成")
        for e in ev2:
            print("   ", e)
        assert any(e == ("arm42", True) for e in ev2)
        assert any(e[0] == "collected" and e[1] == 41 and e[2] == 42 for e in ev2)
        p2.join(timeout=10)

        # ---- 阶段 3：四工位齐片 + 早曝光晚交 + 退卡暂停并发 ----
        print("[3] 四工位齐片；退卡搬片暂停期间闲通道继续交片/收片/成组读取")
        p3, q3 = _spawn(worker_stage3, workdir)
        ev3 = []
        _wait(lambda: (_drain(q3, ev3), any(e[0] == "done3" for e in ev3))[1],
              "阶段 3 完成", timeout=40)
        for e in ev3:
            print("   ", e)
        assert any(e == ("station2_keeps", 50) for e in ev3), "工位应保留最大曝光号 50"
        assert any(e == ("black_centroid", None) for e in ev3), "全黑片重心应为 None"
        assert any(e == ("collect_during_evac_pause", 52) for e in ev3)
        assert any(e[0] == "after_abort" for e in ev3), "阶段 3 应主动放弃退卡"
        p3.join(timeout=10)

        # 阶段 3 的暂停搬片已真实借出行缓冲：峰值反映搬运期间的占用
        peak = mgr.get_meter(workdir).peak()
        print(f"    实测两卡同时在借行缓冲峰值: {peak} 字节（限额 8192）")
        assert 0 < peak <= 8192, "搬运期间应真实借出行缓冲"

        # ---- 阶段 4：退卡途中强停 ----
        print("[4] 退卡途中强停采集子进程")
        p4, q4 = _spawn(worker_stage4, workdir)
        ev4 = []
        _wait(lambda: (_drain(q4, ev4), any(e[0] == "ready_to_kill" for e in ev4))[1],
              "阶段 4 进入暂停")
        p4.kill()
        p4.join(timeout=10)
        print(f"    已强停（exit={p4.exitcode}），两卡原位保留")

        # ---- 阶段 5：两卡重开重办退卡 ----
        print("[5] 两卡原位重开，重办同一次退卡")
        p5, q5 = _spawn(worker_stage5, workdir)
        ev5 = []
        _wait(lambda: (_drain(q5, ev5), any(e[0] == "done5" for e in ev5))[1],
              "阶段 5 完成", timeout=30)
        for e in ev5:
            print("   ", e)
        p5.join(timeout=10)

        # ---- 阶段 6：单用留卡重开，复核完整线像 ----
        print("[6] 单用留卡 A 重开（B 已可拔走），按请求顺序成组读回")
        p6, q6 = _spawn(worker_stage6_single, workdir)
        ev6 = []
        _wait(lambda: (_drain(q6, ev6), any(e[0] == "done6" for e in ev6))[1],
              "阶段 6 完成")
        for e in ev6:
            print("   ", e)
        p6.join(timeout=10)

        # ---- 阶段 7：空卡组 ----
        print("[7] 空卡组")
        srv_empty, _ = start_server(empty_dir, ())
        try:
            p7, q7 = _spawn(worker_stage7_empty, empty_dir)
            ev7 = []
            _wait(lambda: (_drain(q7, ev7), any(e[0] == "done7" for e in ev7))[1],
                  "阶段 7 完成")
            for e in ev7:
                print("   ", e)
            assert any(e[0] == "empty_read" and e[1] == [None, None, None, None]
                       for e in ev7)
            assert any(e[0] == "empty_arm" and e[1] is False for e in ev7)
            p7.join(timeout=10)
        finally:
            srv_empty.shutdown()

        print("=" * 72)
        print("全部演示断言通过。")
        return 0
    finally:
        try:
            server.shutdown()
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
            shutil.rmtree(empty_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
