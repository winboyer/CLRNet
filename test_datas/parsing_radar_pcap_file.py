"""Parse ARS408 UDP payloads from a pcap file and count valid targets per frame.

The counting rule deliberately removes distance/RCS threshold filtering.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Generator, Iterable, List, Optional, Tuple


VALID_FRAME_HEADS = {0x1B, 0x2B, 0x3B}


def _detect_pcap_endian_and_ns(magic_bytes: bytes) -> Tuple[str, bool]:
	if magic_bytes == b"\xd4\xc3\xb2\xa1":
		return "<", False
	if magic_bytes == b"\xa1\xb2\xc3\xd4":
		return ">", False
	if magic_bytes == b"\x4d\x3c\xb2\xa1":
		return "<", True
	if magic_bytes == b"\xa1\xb2\x3c\x4d":
		return ">", True
	raise ValueError("Unsupported pcap magic number")


def iter_pcap_packets(pcap_path: Path) -> Generator[bytes, None, int]:
	"""Yield raw L2 packet bytes from a classic .pcap file."""
	with pcap_path.open("rb") as f:
		global_hdr = f.read(24)
		if len(global_hdr) != 24:
			raise ValueError("Invalid pcap: global header is incomplete")

		endian, _ = _detect_pcap_endian_and_ns(global_hdr[:4])
		_ver_major, _ver_minor, _tz, _sigfigs, _snaplen, _network = struct.unpack(
			f"{endian}HHIIII", global_hdr[4:]
		)

		pkt_count = 0
		while True:
			pkt_hdr = f.read(16)
			if not pkt_hdr:
				break
			if len(pkt_hdr) != 16:
				raise ValueError("Invalid pcap: packet header is incomplete")

			_ts_sec, _ts_frac, incl_len, _orig_len = struct.unpack(f"{endian}IIII", pkt_hdr)
			data = f.read(incl_len)
			if len(data) != incl_len:
				raise ValueError("Invalid pcap: packet payload is incomplete")

			pkt_count += 1
			yield data

	return pkt_count


def _extract_udp_payload_from_ethernet(frame: bytes) -> Optional[bytes]:
	if len(frame) < 14:
		return None

	eth_type = struct.unpack("!H", frame[12:14])[0]
	l3_offset = 14

	# VLAN tag
	if eth_type == 0x8100 and len(frame) >= 18:
		eth_type = struct.unpack("!H", frame[16:18])[0]
		l3_offset = 18

	if eth_type != 0x0800:
		return None

	if len(frame) < l3_offset + 20:
		return None

	ip_hdr = frame[l3_offset:]
	version_ihl = ip_hdr[0]
	version = version_ihl >> 4
	ihl = (version_ihl & 0x0F) * 4
	if version != 4 or len(ip_hdr) < ihl + 8:
		return None

	proto = ip_hdr[9]
	if proto != 17:
		return None

	udp_start = l3_offset + ihl
	udp_hdr = frame[udp_start:udp_start + 8]
	_src_port, _dst_port, udp_len, _checksum = struct.unpack("!HHHH", udp_hdr)
	payload_start = udp_start + 8
	payload_end = payload_start + max(udp_len - 8, 0)
	if payload_end > len(frame):
		payload_end = len(frame)
	if payload_start >= payload_end:
		return None

	return frame[payload_start:payload_end]


def _decode_targets_no_distance_rcs_filter(raw_data: bytes, frame_size: int = 16) -> List[List[float]]:
	targets: List[List[float]] = []
	frame_count = len(raw_data) // frame_size
	for i in range(frame_count):
		offset = i * frame_size
		can_frame = raw_data[offset:offset + frame_size]
		if len(can_frame) < frame_size:
			continue

		data = can_frame[4:16]
		if len(data) < 9:
			continue
		if data[0] not in VALID_FRAME_HEADS:
			continue

		object_id = data[1]
		object_distance_x = ((data[2] * 32) + (data[3] >> 3)) * 0.2 - 500
		object_distance_y = (((data[3] & 0x07) * 256) + data[4]) * 0.2 - 204.6
		object_v_x = ((data[5] * 4) + (data[6] >> 6)) * 0.25 - 128
		object_v_y = (((data[6] & 0x3F) * 8) + (data[7] >> 5)) * 0.25 - 64
		object_rcs = data[8] * 0.5 - 64

		targets.append([
			float(object_id),
			float(object_distance_x),
			float(object_distance_y),
			float(object_rcs),
			float(object_v_x),
			float(object_v_y),
		])

	return targets


def count_valid_targets_per_frame(pcap_path: Path) -> List[Tuple[int, int]]:
	"""Return [(frame_index, valid_target_count), ...].

	A frame means one UDP packet in this pcap parser.
	"""
	stats: List[Tuple[int, int]] = []
	frame_idx = 0
	for packet in iter_pcap_packets(pcap_path):
		payload = _extract_udp_payload_from_ethernet(packet)
		if payload is None:
			continue
		targets = _decode_targets_no_distance_rcs_filter(payload)
		frame_idx += 1
		stats.append((frame_idx, len(targets)))
	return stats


def print_stats(stats: Iterable[Tuple[int, int]], only_nonzero: bool = False) -> None:
	rows = list(stats)
	if not rows:
		print("No UDP radar frames found in the pcap.")
		return

	print("frame_index, valid_targets")
	for frame_idx, count in rows:
		if only_nonzero and count == 0:
			continue
		print(f"{frame_idx}, {count}")

	counts = [c for _, c in rows]
	total_frames = len(rows)
	nonzero_frames = sum(1 for c in counts if c > 0)
	total_targets = sum(counts)
	min_count = min(counts)
	max_count = max(counts)
	avg_count = total_targets / total_frames

	print("\nSummary")
	print(f"total_frames={total_frames}")
	print(f"frames_with_targets={nonzero_frames}")
	print(f"total_targets={total_targets}")
	print(f"min_targets_per_frame={min_count}")
	print(f"max_targets_per_frame={max_count}")
	print(f"avg_targets_per_frame={avg_count:.3f}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Parse radar pcap and count valid targets per UDP frame (without distance/RCS filtering)."
	)
	parser.add_argument(
		"pcap_path",
		nargs="?",
		default="/Users/jinyfeng/radar.pcap",
		help="Path to .pcap file",
	)
	parser.add_argument(
		"--only-nonzero",
		action="store_true",
		help="Only print frames where valid target count > 0",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	pcap_path = Path(args.pcap_path)
	if not pcap_path.exists():
		raise FileNotFoundError(f"PCAP file not found: {pcap_path}")

	stats = count_valid_targets_per_frame(pcap_path)
	print_stats(stats, only_nonzero=args.only_nonzero)


if __name__ == "__main__":
	main()
