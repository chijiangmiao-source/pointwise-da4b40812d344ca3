# -*- coding: utf-8 -*-
"""linecam —— 线阵相机双卡采集库。

公开入口
========
* :func:`open` —— 打开在场卡与同一台相机，返回采集进程句柄
* :class:`LinecamInUse` —— 同一组卡已被其他采集进程占用
* :mod:`linecam.sim` —— 文件卡与相机模拟器（测试/演示用）
"""
from .device import Device, LinecamError, LinecamInUse, open
from .sim import BufferMeter, FileCard, SimCamera

__all__ = [
    "open",
    "Device",
    "LinecamError",
    "LinecamInUse",
    "FileCard",
    "SimCamera",
    "BufferMeter",
]
