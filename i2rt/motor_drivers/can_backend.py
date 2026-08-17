"""CAN backend resolution.

SocketCAN is a Linux kernel subsystem, so the `socketcan` default cannot work on macOS --
`can.interface.Bus(interface="socketcan", ...)` fails there with OSError errno 43 (EPROTONOSUPPORT).
On macOS we fall back to python-can's `gs_usb` backend, which drives candleLight/CANable adapters
through libusb in userspace and needs no kernel support.

Bit timing needs no special handling here: python-can's gs_usb backend derives it from the clock the
adapter reports (via can.BitTiming.from_sample_point) rather than from the `gs_usb` package's own
lookup table, so non-48/80 MHz adapters such as the 170 MHz CANable2 are configured correctly.

Set I2RT_CAN_BUSTYPE to override the backend choice (e.g. `slcan` for serial-firmware adapters).
"""

import logging
import os
import re
import sys
import time
from typing import Any, Optional, Tuple

import can

_macos_shim_applied = False
_timing_patch_applied = False


def _solve_bit_timing(fclk: int, bitrate: int, cap: Any, sample_point: float = 0.875) -> Any:
    """Find (brp, tseg1, tseg2) hitting `bitrate` exactly, as close to `sample_point` as possible.

    One bit spans `1 + tseg1 + tseg2` time quanta, each lasting `brp / fclk` seconds, so an exact
    bitrate needs `fclk / (brp * bitrate)` to be a whole number of quanta. Candidates are scored on
    sample-point error, then on higher quantum count (finer resynchronization granularity).
    """
    best = None
    for brp in range(max(1, cap.brp_min), min(cap.brp_max, 1024) + 1, cap.brp_inc or 1):
        quanta, remainder = divmod(fclk, brp * bitrate)
        if remainder or quanta < 4:
            continue
        tseg1 = round(quanta * sample_point) - 1
        tseg2 = quanta - 1 - tseg1
        if not (cap.tseg1_min <= tseg1 <= cap.tseg1_max and cap.tseg2_min <= tseg2 <= cap.tseg2_max):
            continue
        error = abs((1 + tseg1) / quanta - sample_point)
        candidate = (round(error, 6), -quanta, brp, tseg1, tseg2)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return None
    _, neg_quanta, brp, tseg1, tseg2 = best
    return brp, tseg1, tseg2, -neg_quanta


def _set_bitrate_any_clock(self: Any, bitrate: int, sample_point: float = 87.5) -> bool:
    """Replacement for GsUsb.set_bitrate that derives timings instead of using a lookup table.

    The upstream method hardcodes tables for 48 MHz and 80 MHz CAN clocks and returns False for
    anything else -- including the 170 MHz CANable2. python-can's GsUsbBus does not use it when
    opening (it computes timing itself), but GsUsbBus.shutdown() DOES call it and then calls
    start() regardless, so on an unsupported clock every close leaves the adapter started with no
    valid timing. That wedges the device until it is physically replugged.
    """
    cap = self.device_capability
    solved = _solve_bit_timing(cap.fclk_can, bitrate, cap, sample_point / 100.0)
    if solved is None:
        logging.error("No valid CAN bit timing for %d bps on a %d Hz clock", bitrate, cap.fclk_can)
        return False

    brp, tseg1, tseg2, quanta = solved
    # gs_usb splits tseg1 into prop_seg + phase_seg1; upstream always uses prop_seg = 1.
    sjw = min(tseg2, cap.sjw_max)
    logging.debug(
        "CAN timing for %d bps @ %d Hz: brp=%d tseg1=%d tseg2=%d sjw=%d (%d tq)",
        bitrate,
        cap.fclk_can,
        brp,
        tseg1,
        tseg2,
        sjw,
        quanta,
    )
    self.set_timing(prop_seg=1, phase_seg1=tseg1 - 1, phase_seg2=tseg2, sjw=sjw, brp=brp)
    return True


def _apply_bit_timing_patch() -> None:
    """Make GsUsb.set_bitrate work on any reported clock, so teardown cannot wedge the adapter."""
    global _timing_patch_applied
    if _timing_patch_applied:
        return

    from gs_usb.gs_usb import GsUsb

    GsUsb.set_bitrate = _set_bitrate_any_clock
    _timing_patch_applied = True
    logging.debug("Applied gs_usb bit-timing solver patch")


def _apply_macos_gs_usb_shim() -> None:
    """Neutralize the Linux-only kernel-driver calls the `gs_usb` package makes unconditionally.

    gs_usb.GsUsb.start() calls detach_kernel_driver(0), which macOS libusb does not implement --
    it raises USBError errno 13 (Access denied) before the device is ever opened. macOS does not
    bind a kernel driver to this vendor-specific device, so there is nothing to detach and making
    both calls inert is safe. Linux is left alone, where the detach is real and required.
    """
    global _macos_shim_applied
    if _macos_shim_applied or sys.platform != "darwin":
        return

    import usb.core

    usb.core.Device.detach_kernel_driver = lambda self, interface: None
    usb.core.Device.is_kernel_driver_active = lambda self, interface: False
    # GsUsb.start() resets the device on every open. On macOS that re-enumerates it and invalidates
    # the handle libusb is holding, so the control transfers that follow are issued against a dead
    # handle: the adapter reports success, moves no frames, and stays unusable until it is
    # physically replugged. There is no kernel driver to shake off here, so the reset buys nothing.
    usb.core.Device.reset = lambda self: None
    _macos_shim_applied = True
    logging.debug("Applied macOS gs_usb kernel-driver and reset shim")


_echo_filtering_bus_class = None


def _get_echo_filtering_bus_class() -> Any:
    """Build (once) a GsUsbBus subclass that hides transmit echoes, matching SocketCAN semantics.

    A gs_usb adapter echoes every frame the host transmits back to the host, and python-can passes
    those echoes through recv() with is_rx=False. SocketCAN does not do this unless explicitly asked
    (receive_own_messages), and the i2rt receive path is written for SocketCAN: it returns the first
    frame it sees and compares its arbitration ID against the expected reply ID. An unfiltered echo
    is therefore consumed *in place of* the motor's answer, the ID comparison fails, and every
    exchange exhausts its retries -- indistinguishable from a dead motor. Dropping non-rx frames
    restores the behavior the rest of the codebase assumes.
    """
    global _echo_filtering_bus_class
    if _echo_filtering_bus_class is not None:
        return _echo_filtering_bus_class

    import usb.util
    from can.interfaces.gs_usb import GsUsbBus

    # Bound here rather than imported inside shutdown(): BusABC.__del__ can call shutdown() while the
    # interpreter is tearing down, at which point sys.meta_path is None and any import raises.
    dispose_resources = usb.util.dispose_resources

    class EchoFilteringGsUsbBus(GsUsbBus):
        def _recv_internal(self, timeout: Optional[float]) -> Tuple[Optional[can.Message], bool]:
            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                msg, already_filtered = super()._recv_internal(remaining)
                if msg is None or msg.is_rx:
                    return msg, already_filtered
                # msg is our own transmit echo; keep waiting for a real reply.
                if deadline is not None and time.monotonic() >= deadline:
                    return None, already_filtered

        def shutdown(self) -> None:
            """Stop and release the device without python-can's reopen dance.

            GsUsbBus.shutdown() re-runs GsUsb.scan() to build a *second* handle to the same device
            and then calls start()/stop() on it, where start() issues a USB reset(). That exists to
            work around a Linux reopen problem; on macOS the extra handle plus the reset leaves the
            adapter unusable until it is physically replugged. Stopping and disposing is sufficient.
            """
            if getattr(self, "_is_shutdown", True):
                return
            can.BusABC.shutdown(self)
            try:
                self.gs_usb.stop()
            except Exception as exc:
                logging.debug("gs_usb stop() during shutdown: %s", exc)
            try:
                dispose_resources(self.gs_usb.gs_usb)
            except Exception as exc:
                logging.debug("gs_usb dispose during shutdown: %s", exc)
            self._is_shutdown = True

    _echo_filtering_bus_class = EchoFilteringGsUsbBus
    return _echo_filtering_bus_class


def _recover_gs_usb_device(index: int) -> None:
    """Release and reset a wedged adapter so the next open succeeds without a physical replug."""
    import usb.util
    from gs_usb.gs_usb import GsUsb

    devices = GsUsb.scan()
    if index >= len(devices):
        logging.warning("No gs_usb device at index %d to recover", index)
        return

    device = devices[index].gs_usb
    for label, action in (("dispose", usb.util.dispose_resources), ("reset", lambda d: d.reset())):
        try:
            action(device)
        except Exception as exc:
            logging.debug("gs_usb %s during recovery: %s", label, exc)
    time.sleep(0.5)  # let the device re-enumerate before the caller reopens it


def _channel_to_index(channel: Any) -> int:
    """Map a channel name to a gs_usb device index.

    gs_usb enumerates adapters by integer index rather than by netdev name, so the trailing digits
    of the usual SocketCAN-style name are reused: "can0" -> 0, "can1" -> 1, "gs_usb2" -> 2.
    """
    if isinstance(channel, int):
        return channel
    match = re.search(r"(\d+)$", str(channel))
    return int(match.group(1)) if match else 0


def open_can_bus(channel: Any, bustype: str = "socketcan", bitrate: int = 1000000) -> can.BusABC:
    """Open a CAN bus, substituting a workable backend where the requested one cannot run."""
    override = os.environ.get("I2RT_CAN_BUSTYPE")
    if override:
        bustype = override
    elif bustype == "socketcan" and sys.platform == "darwin":
        bustype = "gs_usb"
        logging.info("SocketCAN is unavailable on macOS; using the gs_usb backend instead")

    if bustype == "gs_usb":
        _apply_macos_gs_usb_shim()
        _apply_bit_timing_patch()
        # gs_usb enumerates adapters by index, and wants it as both `channel` and `index`.
        index = _channel_to_index(channel)
        bus_class = _get_echo_filtering_bus_class()
        try:
            return bus_class(channel=index, index=index, bitrate=bitrate)
        except Exception as exc:
            logging.warning("gs_usb open failed (%s); resetting adapter and retrying", exc)
            _recover_gs_usb_device(index)
            return bus_class(channel=index, index=index, bitrate=bitrate)

    return can.interface.Bus(interface=bustype, channel=channel, bitrate=bitrate)
