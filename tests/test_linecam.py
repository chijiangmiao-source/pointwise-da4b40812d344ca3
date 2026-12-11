# -*- coding: utf-8 -*-
"""linecam 库的单元测试（全部使用进程内文件卡/相机模拟器）。"""
import os
import shutil
import tempfile
import threading
import time
import unittest

import linecam
from linecam import FileCard, LinecamInUse, SimCamera
from linecam.sim import BufferMeter


def make_env(card_names=("A", "B")):
    d = tempfile.mkdtemp(prefix="linecam-test-")
    meter = BufferMeter()
    cards = {n: FileCard(d, n, meter) for n in card_names}
    cam = SimCamera()
    return d, cards, cam, meter


def arm_wait(dev, cam, lane, station, shot, timeout=10):
    assert dev.arm(lane, station, shot)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        stt = cam.status(lane)
        if stt is not None and stt[4]:
            return dev.collect(lane)
        time.sleep(0.01)
    raise TimeoutError(f"shot {shot} 未在时限内落盘")


class BasicFlowTest(unittest.TestCase):
    def setUp(self):
        self.d, self.cards, self.cam, self.meter = make_env()
        self.cam.set_pause_hook(None)
        for c in self.cards.values():
            c.set_pause_hook(None)
            c.set_evac_hook(None)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_empty_cards(self):
        dev = linecam.open({}, self.cam)
        self.assertEqual(dev.read([0, 1, 2, 3]), [None, None, None, None])
        self.assertIsNone(dev.collect(0))
        self.assertFalse(dev.arm(0, 0, 1))
        dev.close()
        # 同一进程不能重复打开空卡组
        dev2 = linecam.open({}, self.cam)
        dev2.close()

    def test_arm_busy_keeps_existing_exposure(self):
        # 用相机钩子把 10 卡在后半页之前，制造确定的“未写完”窗口
        gate = threading.Event()
        entered = threading.Event()

        def cam_hook(lane, card_name, h):
            if lane == 0 and h == 1:
                entered.set()
                gate.wait(5)

        self.cam.set_pause_hook(cam_hook)
        with linecam.open(self.cards, self.cam) as dev:
            self.assertTrue(dev.arm(0, 0, 10))
            self.assertTrue(entered.wait(10))
            self.assertFalse(dev.arm(0, 0, 11))  # 通道忙
            self.assertEqual(self.cam.status(0)[1], 10)  # 原曝光保留
            self.assertIsNone(dev.collect(0))  # 尚未写完
            self.assertEqual(self.cam.status(0)[1], 10)  # 通道未释放
            gate.set()
            end = time.monotonic() + 10
            while time.monotonic() < end:
                if self.cam.status(0) and self.cam.status(0)[4]:
                    break
                time.sleep(0.01)
            self.assertEqual(dev.collect(0), 10)
            self.assertIsNone(dev.collect(0))  # 已收妥释放，空闲 None
            self.cam.set_pause_hook(None)      # 解除相机暂停再 arm 下一幅
            # 通道释放后可再 arm
            self.assertTrue(dev.arm(0, 0, 12))
            # 12 已在曝，等全幅落盘后收妥（不再重复 arm）
            end = time.monotonic() + 10
            while time.monotonic() < end:
                if self.cam.status(0) and self.cam.status(0)[4]:
                    break
                time.sleep(0.01)
            self.assertEqual(dev.collect(0), 12)
            self.assertIsNone(dev.collect(0))

    def test_collect_and_read_order_and_duplicate_station(self):
        with linecam.open(self.cards, self.cam) as dev:
            arm_wait(dev, self.cam, 0, 0, 10)
            arm_wait(dev, self.cam, 1, 1, 11)
            rows = dev.read([1, 0, 0])
            self.assertEqual([r[0] for r in rows], [11, 10, 10])
            for r in rows:
                self.assertEqual(len(r[1]), 4096)
                self.assertIsInstance(r[2], int)

    def test_latest_shot_kept_late_delivery(self):
        with linecam.open(self.cards, self.cam) as dev:
            arm_wait(dev, self.cam, 0, 2, 100)
            # 更早的 99 晚交
            arm_wait(dev, self.cam, 1, 2, 99)
            rows = dev.read([2])
            self.assertEqual(rows[0][0], 100)
            # 通道已释放
            self.assertIsNone(dev.collect(1))

    def test_black_frame_centroid_none(self):
        self.cam.mark_black(7)
        with linecam.open(self.cards, self.cam) as dev:
            arm_wait(dev, self.cam, 0, 0, 7)
            self.assertEqual(dev.read([0])[0][2], None)

    def test_centroid_math(self):
        from linecam.device import _centroid
        raw = bytearray(4096)
        raw[100] = 1
        raw[300] = 3
        self.assertEqual(_centroid(bytes(raw)), 250)  # (100+900)//4
        self.assertIsNone(_centroid(b"\x00" * 4096))

    def test_invalid_arguments(self):
        with linecam.open(self.cards, self.cam) as dev:
            with self.assertRaises(ValueError):
                dev.arm(2, 0, 1)
            with self.assertRaises(ValueError):
                dev.arm(0, 4, 1)
            with self.assertRaises(ValueError):
                dev.arm(0, 0, 0)
            with self.assertRaises(ValueError):
                dev.arm(0, 0, 1 << 64)
            with self.assertRaises(ValueError):
                dev.read([9])
            with self.assertRaises(ValueError):
                dev.collect(-1)

    def test_two_lanes_concurrent(self):
        with linecam.open(self.cards, self.cam) as dev:
            self.assertTrue(dev.arm(0, 0, 20))
            self.assertTrue(dev.arm(1, 1, 21))
            done = {}

            def collector(lane):
                end = time.monotonic() + 10
                while time.monotonic() < end:
                    s = dev.collect(lane)
                    if s is not None:
                        done[lane] = s
                        return
                    time.sleep(0.01)

            ts = [threading.Thread(target=collector, args=(l,)) for l in (0, 1)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(done, {0: 20, 1: 21})

    def test_multithreaded_stress_with_concurrent_readers(self):
        """一个采集进程内多个线程并发 arm/collect/read，结果一致、无页泄漏。"""
        with linecam.open(self.cards, self.cam) as dev:
            errors = []
            stop = threading.Event()
            # 两通道各一条采集线程，工位轮转、曝光号全局严格递增
            shot_lock = threading.Lock()
            next_shot = [1000]

            def lane_worker(lane):
                try:
                    for i in range(20):
                        station = i % 4
                        with shot_lock:
                            shot = next_shot[0]
                            next_shot[0] += 1
                        end = time.monotonic() + 10
                        while time.monotonic() < end:
                            if dev.arm(lane, station, shot):
                                break
                            time.sleep(0.005)
                        else:
                            raise AssertionError(f"arm {shot} 持续失败")
                        end = time.monotonic() + 10
                        while time.monotonic() < end:
                            stt = self.cam.status(lane)
                            if stt is not None and stt[4]:
                                break
                            time.sleep(0.005)
                        end = time.monotonic() + 10
                        while time.monotonic() < end:
                            if dev.collect(lane) == shot:
                                break
                            time.sleep(0.005)
                        else:
                            raise AssertionError(f"collect {shot} 失败")
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            def reader_worker():
                try:
                    while not stop.wait(0.01):
                        rows = dev.read([0, 1, 2, 3, 1, 0])
                        self.assertEqual(len(rows), 6)
                        # 重复工位返回一致结果
                        self.assertEqual(
                            rows[0][0] if rows[0] else None,
                            rows[5][0] if rows[5] else None,
                        )
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            readers = [threading.Thread(target=reader_worker) for _ in range(3)]
            lanes = [threading.Thread(target=lane_worker, args=(l,)) for l in (0, 1)]
            for t in readers + lanes:
                t.start()
            for t in lanes:
                t.join(timeout=60)
                self.assertFalse(t.is_alive())
            stop.set()
            for t in readers:
                t.join(timeout=10)
            self.assertEqual(errors, [])

            # 四工位都有片，且每个工位保留其最大曝光号
            final = dev.read([0, 1, 2, 3])
            self.assertTrue(all(r is not None for r in final))
            # 没有空闲通道残留
            self.assertIsNone(dev.collect(0))
            self.assertIsNone(dev.collect(1))
            # 页账实相符：每个 DATA 页都被某个工位引用，无 BUSY 泄漏
            data_pages = {g for g, v in enumerate(dev._state.pagemap)
                          if v == 2}
            referenced = {p for _shot, p in dev._state.stations}
            self.assertEqual(data_pages, referenced)
            busy = [g for g, v in enumerate(dev._state.pagemap) if v == 1]
            self.assertEqual(busy, [])


class EvacuationTest(unittest.TestCase):
    def setUp(self):
        self.d, self.cards, self.cam, self.meter = make_env()
        self.cam.set_pause_hook(None)
        for c in self.cards.values():
            c.set_pause_hook(None)
            c.set_evac_hook(None)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _fill_all_stations(self, dev):
        """填满四工位；页面分配跨 A/B 两卡（每张卡保证有 DATA 页）。"""
        shots = {}
        for station in range(4):
            lane = station % 2
            shot = 100 + station
            arm_wait(dev, self.cam, lane, station, shot)
            shots[station] = shot
        pages = [dev._state.stations[s][1] for s in range(4)]
        self.assertTrue(any(p < 8 for p in pages) and any(p >= 8 for p in pages),
                        f"四工位页应分布在两卡上，实际 {pages}")
        return shots

    def test_evacuate_moves_all_stations_to_remaining_card(self):
        with linecam.open(self.cards, self.cam) as dev:
            shots = self._fill_all_stations(dev)
            dev.evacuate("B")
            rows = dev.read([0, 1, 2, 3])
            self.assertEqual([r[0] for r in rows], [shots[i] for i in range(4)])
            # 所有数据页都落在留卡 A（全局页 0..7）
            for _shot, gpage in [(dev._state.stations[s][0], dev._state.stations[s][1])
                                 for s in range(4)]:
                self.assertLess(gpage, 8)
        # 留卡单卡重开，结果一致
        cards_a = {"A": FileCard(self.d, "A", self.meter)}
        with linecam.open(cards_a, self.cam) as dev:
            rows = dev.read([0, 1, 2, 3])
            self.assertEqual([r[0] for r in rows], [shots[i] for i in range(4)])
            # B 卡扇区已被清零
        self.assertEqual(self.cards["B"].sector(0), b"\x00" * 512)
        self.assertEqual(self.cards["B"].sector(1), b"\x00" * 512)

    def test_evacuate_refuses_with_single_card(self):
        d2, cards2, cam2, _ = make_env(("A",))
        try:
            with linecam.open(cards2, cam2) as dev:
                with self.assertRaises(ValueError):
                    dev.evacuate("A")
        finally:
            shutil.rmtree(d2, ignore_errors=True)

    def test_buffer_peak_never_exceeds_8192(self):
        with linecam.open(self.cards, self.cam) as dev:
            self._fill_all_stations(dev)
            dev.evacuate("B")
        self.assertLessEqual(self.meter.peak(), 8192)
        self.assertEqual(self.meter.current(), 0)

    def test_idle_lane_works_during_paused_evacuation(self):
        with linecam.open(self.cards, self.cam) as dev:
            self._fill_all_stations(dev)
            gate = threading.Event()
            hits = []

            def hook(card_name, h):
                if card_name == "B" and h == 0 and not hits:
                    hits.append(True)
                    gate.wait(10)

            self.cards["B"].set_evac_hook(hook)
            result = {}

            def do_evac():
                dev.evacuate("B")
                result["ok"] = True

            t = threading.Thread(target=do_evac)
            t.start()
            end = time.monotonic() + 10
            while time.monotonic() < end and not hits:
                time.sleep(0.01)
            self.assertTrue(hits)
            # 退卡搬片暂停期间，另一闲通道完整交片、收片、成组读
            self.assertTrue(dev.arm(1, 0, 200))
            end = time.monotonic() + 10
            while time.monotonic() < end:
                if self.cam.status(1) and self.cam.status(1)[4]:
                    break
                time.sleep(0.01)
            self.assertEqual(dev.collect(1), 200)
            rows = dev.read([0, 1, 2, 3])
            self.assertEqual(len(rows), 4)
            gate.set()
            t.join(timeout=20)
            self.assertTrue(result.get("ok"))
            self.cards["B"].set_evac_hook(None)

    def test_abort_evacuation_rolls_back_and_keeps_source_pages(self):
        from linecam.device import EvacuationAborted
        with linecam.open(self.cards, self.cam) as dev:
            shots = self._fill_all_stations(dev)
            before_pages = [dev._state.stations[s][1] for s in range(4)]
            gate = threading.Event()
            entered = threading.Event()

            def hook(card_name, h):
                if card_name == "B" and h == 0:
                    entered.set()
                    gate.wait(10)

            self.cards["B"].set_evac_hook(hook)
            result = {}

            def do_evac():
                try:
                    dev.evacuate("B")
                except EvacuationAborted:
                    result["aborted"] = True

            t = threading.Thread(target=do_evac)
            t.start()
            self.assertTrue(entered.wait(10))
            # 仍在暂停点时请求取消，再放行：退卡线程在落任何半页前中止
            dev.abort_evacuation()
            gate.set()
            t.join(timeout=10)
            self.assertTrue(result.get("aborted"))
            self.cards["B"].set_evac_hook(None)
            # 工位片全部留在原卡原页，无退卡标志残留
            self.assertEqual(
                [dev._state.stations[s][1] for s in range(4)], before_pages
            )
            self.assertEqual(dev._state.flags, 0)
            # 取消后可重新发起一次完整退卡并成功
            dev.evacuate("B")
            rows = dev.read([0, 1, 2, 3])
            self.assertEqual([r[0] for r in rows],
                             [shots[i] for i in range(4)])
            for r in rows:
                self.assertLess(dev._state.stations[rows.index(r)][1], 8)

    def test_crash_during_evacuation_redo(self):
        with linecam.open(self.cards, self.cam) as dev:
            self._fill_all_stations(dev)
            gate = threading.Event()
            entered = threading.Event()

            def hook(card_name, h):
                if card_name == "B" and h == 0:
                    entered.set()
                    gate.wait(10)

            self.cards["B"].set_evac_hook(hook)
            # 守护线程模拟强停：进程死亡时线程被直接放弃，状态停在半搬状态
            t = threading.Thread(target=dev.evacuate, args=("B",), daemon=True)
            t.start()
            self.assertTrue(entered.wait(10))
            # 不解除阻塞、不等待线程，直接“杀死”句柄所在进程的视角：
            # 用一个新句柄在同目录重开（旧线程随后随测试结束消亡）
        gate.set()
        self.cards["B"].set_evac_hook(None)
        time.sleep(0.2)  # 让被放弃的线程尽量走完或停在任意一步
        # 两卡原位重开，重办同一次退卡
        with linecam.open(self.cards, self.cam) as dev2:
            dev2.evacuate("B")
            shots = [r[0] for r in dev2.read([0, 1, 2, 3])]
            self.assertEqual(shots, [100, 101, 102, 103])
            for gpage in [dev2._state.stations[s][1] for s in range(4)]:
                self.assertLess(gpage, 8)  # 全部落在留卡 A

    def test_double_crash_during_evacuation_still_redos(self):
        """连续两次在退卡搬运中“强停”，两次原位重开后仍能把同一退卡办完。

        真实 SIGKILL 会连同退卡线程一起杀死且不执行 close()。这里用
        “线程在暂停点被放弃、恢复后立即抛异常终止”来等价模拟：持久状态
        停在日志已登记、搬页未提交的位置，新句柄凭过期租约接管重办。
        """
        class SimulatedCrash(Exception):
            pass

        def crash_hook(card_name, h):
            raise SimulatedCrash("退卡线程随采集进程被强停")

        # ---- 第一次强停 ----
        dev1 = linecam.open(self.cards, self.cam)
        self._fill_all_stations(dev1)
        self.cards["B"].set_evac_hook(crash_hook)

        def evac_or_crash(handle):
            try:
                handle.evacuate("B")
            except SimulatedCrash:
                pass  # 等价于退卡线程随采集进程被杀死

        t = threading.Thread(target=evac_or_crash, args=(dev1,), daemon=True)
        t.start()
        t.join(timeout=10)
        self.assertFalse(t.is_alive())
        # 不调用 close：模拟进程被杀死，退卡标志仍在持久状态里
        self.assertTrue(dev1._state.flags & 1)
        # 让旧租约过期，新句柄才能接管
        dev1._state.lock_ms = int(time.time() * 1000) - 10_000
        dev1._persist_locked()

        with linecam.open(self.cards, self.cam) as dev2:
            self.assertTrue(dev2._state.flags & 1, "重开应看到退卡仍在进行")

            # ---- 第二次强停（再次死在搬页暂停点） ----
            t2 = threading.Thread(target=evac_or_crash, args=(dev2,), daemon=True)
            t2.start()
            t2.join(timeout=10)
            self.assertFalse(t2.is_alive())
            self.assertTrue(dev2._state.flags & 1)
            dev2._state.lock_ms = int(time.time() * 1000) - 10_000
            dev2._persist_locked()

        # ---- 第三次重开，移除故障，正式办完同一次退卡 ----
        self.cards["B"].set_evac_hook(None)
        with linecam.open(self.cards, self.cam) as dev3:
            dev3.evacuate("B")
            rows = dev3.read([0, 1, 2, 3])
            self.assertEqual([r[0] for r in rows], [100, 101, 102, 103])
            for gpage in [dev3._state.stations[s][1] for s in range(4)]:
                self.assertLess(gpage, 8)
            self.assertEqual(dev3._state.flags, 0)

    def test_collect_interrupted_can_recollect(self):
        with linecam.open(self.cards, self.cam) as dev:
            dev.arm(0, 0, 300)
            end = time.monotonic() + 10
            while time.monotonic() < end:
                if self.cam.status(0) and self.cam.status(0)[4]:
                    break
                time.sleep(0.01)
        # 未 collect 就关闭（模拟收片中断）：相机完成项仍保留
        with linecam.open(self.cards, self.cam) as dev:
            # 重开后既可能已收妥也可能没收；这里相机项还在，再次 collect 办完
            self.assertEqual(dev.collect(0), 300)
            self.assertEqual(dev.read([0])[0][0], 300)
            # 再重开，已收妥片按原曝光号参与读回
        with linecam.open(self.cards, self.cam) as dev:
            self.assertEqual(dev.read([0])[0][0], 300)
            self.assertIsNone(dev.collect(0))

    def test_camera_half_finishes_then_reopen(self):
        # 相机停在前半页时关闭采集句柄，恢复后相机写完，重开可收
        gate = threading.Event()
        entered = threading.Event()

        def hook(lane, card_name, h):
            if lane == 0 and h == 1:
                entered.set()
                gate.wait(10)

        self.cam.set_pause_hook(hook)
        with linecam.open(self.cards, self.cam) as dev:
            self.assertTrue(dev.arm(0, 0, 400))
            self.assertTrue(entered.wait(10))
        # 句柄关闭后放行相机写线程
        gate.set()
        end = time.monotonic() + 10
        while time.monotonic() < end:
            s = self.cam.status(0)
            if s and s[4]:
                break
            time.sleep(0.01)
        with linecam.open(self.cards, self.cam) as dev:
            self.assertEqual(dev.collect(0), 400)
            self.assertEqual(dev.read([0])[0][0], 400)

    def test_corrupt_sector_falls_back_to_good_copy(self):
        with linecam.open(self.cards, self.cam) as dev:
            arm_wait(dev, self.cam, 0, 0, 500)
            dev.close()
        # 砸坏一个扇区，另一个 A/B 副本仍可恢复
        self.cards["A"].set_sector(0, b"\xff" * 512)
        with linecam.open(self.cards, self.cam) as dev:
            self.assertEqual(dev.read([0])[0][0], 500)

    def test_single_process_lease_enforced(self):
        with linecam.open(self.cards, self.cam) as dev:
            with self.assertRaises(LinecamInUse):
                linecam.open(self.cards, SimCamera())
        # 关闭后租约释放，可立即重开
        with linecam.open(self.cards, self.cam) as dev:
            self.assertIsNotNone(dev)

    def test_stale_lease_after_dead_process_is_taken_over(self):
        with linecam.open(self.cards, self.cam) as dev:
            dev._state.lock_ms = int(time.time() * 1000) - 10_000
            dev._persist_locked()
        # 旧租约已过期：新句柄直接接管
        with linecam.open(self.cards, self.cam) as dev:
            arm_wait(dev, self.cam, 0, 0, 600)
            self.assertEqual(dev.read([0])[0][0], 600)

    def test_raw_bytes_identical_after_evacuation(self):
        import zlib
        with linecam.open(self.cards, self.cam) as dev:
            arm_wait(dev, self.cam, 0, 0, 700)
            before = dev.read([0])[0][1]
            dev.evacuate("B")
            after = dev.read([0])[0][1]
            self.assertEqual(before, after)
            self.assertEqual(zlib.crc32(before), zlib.crc32(after))


if __name__ == "__main__":
    unittest.main(verbosity=2)
