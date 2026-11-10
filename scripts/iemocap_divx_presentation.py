"""Strict, local MPEG4/DivX presentation-order audit.

The AVI packet timestamps of packed B-frames are not presentation timestamps.
Parse the original coded VOP clock, drain a pending packed tail with one non-image
control packet, and retain every original timestamp. The relative AVI clock is
an explicit candidate clock; this module cannot approve AV synchronization, ROI,
remote data, or training. No re-encoding or input writes are performed.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import io
import re

START = b"\x00\x00\x01"


class HeaderError(ValueError):
    pass


class Bits:
    def __init__(self, data):
        self.data = data
        self.offset = 0

    def get(self, count):
        if count < 0 or self.offset + count > len(self.data) * 8:
            raise HeaderError("Truncated MPEG4 header")
        value = 0
        for _ in range(count):
            value = (value << 1) | ((self.data[self.offset // 8] >> (7 - self.offset % 8)) & 1)
            self.offset += 1
        return value

    def marker(self):
        if self.get(1) != 1:
            raise HeaderError("Invalid MPEG4 marker bit")


def start_units(data):
    """Yield byte offsets and start-code payloads without changing source bytes."""
    position = 0
    while True:
        found = data.find(START, position)
        if found < 0:
            return
        if found + 4 > len(data):
            raise HeaderError("Truncated start code")
        end = data.find(START, found + 4)
        yield found, data[found + 3], data[found + 4:end if end >= 0 else len(data)]
        position = found + 4


def parse_vol(data):
    """Read rectangular non-studio VOL timing; unsupported forms fail closed."""
    b = Bits(data)
    b.get(1)
    object_type = b.get(8)
    if object_type not in (1, 17):
        raise HeaderError("Unsupported MPEG4 object type")
    has_identifier = b.get(1)
    version = b.get(4) if has_identifier else 1
    if has_identifier:
        b.get(3)
    aspect = b.get(4)
    if aspect == 15:
        if not b.get(8) or not b.get(8):
            raise HeaderError("Invalid pixel aspect")
    if b.get(1):
        if b.get(2) != 1:
            raise HeaderError("Unsupported chroma format")
        b.get(1)
        if b.get(1):
            b.get(15); b.marker(); b.get(15); b.marker()
            b.get(15); b.marker(); b.get(3); b.get(11); b.marker()
            b.get(15); b.marker()
    if b.get(2) != 0:
        raise HeaderError("Only rectangular VOL is supported")
    b.marker()
    resolution = b.get(16)
    if resolution == 0:
        raise HeaderError("Zero VOP clock resolution")
    increment_bits = max(1, (resolution - 1).bit_length())
    b.marker()
    fixed_increment = b.get(increment_bits) if b.get(1) else None
    if fixed_increment is not None and not 0 < fixed_increment < resolution:
        raise HeaderError("Invalid fixed VOP increment")
    b.marker(); width = b.get(13); b.marker(); height = b.get(13); b.marker()
    if not width or not height:
        raise HeaderError("Zero VOL geometry")
    return dict(object_type=object_type, version=version, resolution=resolution,
                increment_bits=increment_bits, fixed_increment=fixed_increment,
                width=width, height=height)


class VOPClock:
    """Track source VOL/GOP/VOP timing in encoded order, including uncoded VOPs."""
    def __init__(self):
        self.vol = None
        self.time_base = 0
        self.last_time_base = 0
        self.coded = []
        self.uncoded = 0

    def feed(self, data, packet_number=0):
        new_records = []
        for offset, code, payload in start_units(data):
            if 0x20 <= code <= 0x2F:
                value = parse_vol(payload)
                if self.vol is not None and self.vol != value:
                    raise HeaderError("Changing VOL configuration")
                self.vol = value
            elif code == 0xB3:
                b = Bits(payload)
                hours = b.get(5); minutes = b.get(6); b.marker(); seconds = b.get(6)
                if hours > 23 or minutes > 59 or seconds > 59:
                    raise HeaderError("Invalid GOP time code")
                self.time_base = seconds + 60 * (minutes + 60 * hours)
            elif code == 0xB6:
                if self.vol is None:
                    raise HeaderError("VOP before supported VOL")
                b = Bits(payload)
                picture_type = b.get(2) + 1
                if picture_type == 4:
                    raise HeaderError("Sprite VOP unsupported")
                modulo = 0
                while b.get(1):
                    modulo += 1
                    if modulo > 60:
                        raise HeaderError("Unbounded VOP modulo time")
                b.marker()
                increment = b.get(self.vol["increment_bits"])
                if increment >= self.vol["resolution"]:
                    raise HeaderError("VOP increment exceeds resolution")
                b.marker()
                coded = bool(b.get(1))
                if picture_type != 3:
                    self.last_time_base = self.time_base
                    self.time_base += modulo
                    clock = self.time_base * self.vol["resolution"] + increment
                else:
                    clock = (self.last_time_base + modulo) * self.vol["resolution"] + increment
                record = dict(packet_number=packet_number, byte_offset=offset,
                              picture_type=picture_type, clock=clock, coded=coded)
                new_records.append(record)
                if coded:
                    self.coded.append(record)
                else:
                    self.uncoded += 1
        return new_records


class PackedAccounting:
    """Require every packed pair to have its exact uncoded timing placeholder.

    AVI packet count includes the initial 7f control. A final packed pair may
    lack a following uncoded placeholder. Coded image count is derived from
    these explicit source records, never from a +/-1 tolerance.
    """
    def __init__(self):
        self.pending_reference_clock = None
        self.pairs = 0
        self.uncoded_placeholders = 0

    def feed(self, records, packet_number):
        if not records:
            if packet_number != 2 or self.pending_reference_clock is not None:
                raise HeaderError("Unexpected empty VOP records")
            return
        if self.pending_reference_clock is not None:
            if len(records) != 1 or records[0]["coded"] or records[0]["picture_type"] != 2 or records[0]["clock"] != self.pending_reference_clock:
                raise HeaderError("Missing or mismatched packed-B uncoded placeholder")
            self.uncoded_placeholders += 1
            self.pending_reference_clock = None
            return
        if len(records) == 1 and records[0]["coded"] and records[0]["picture_type"] in (1, 2):
            return
        if len(records) == 2 and all(r["coded"] for r in records) and records[0]["picture_type"] in (1, 2) and records[1]["picture_type"] == 3 and records[1]["clock"] < records[0]["clock"]:
            self.pairs += 1
            self.pending_reference_clock = records[0]["clock"]
            return
        raise HeaderError("Unexplained packed-VOP structure")

    def expected_images(self, packet_count):
        pending = self.pending_reference_clock is not None
        if self.uncoded_placeholders != self.pairs - int(pending):
            raise HeaderError("Packed placeholder balance mismatch")
        return packet_count - 1 + int(pending)


def match_presentation(coded, frames, expected_images, container_time_base, resolution):
    """Bind decoded display order to all coded source VOPs; no image reordering."""
    if not coded or len(coded) != expected_images or len(frames) != expected_images:
        raise HeaderError("Coded VOP / decoded image count mismatch")
    ordered = sorted(coded, key=lambda r: r["clock"])
    clocks = [r["clock"] for r in ordered]
    if len(set(clocks)) != len(clocks) or clocks[0] != 0:
        raise HeaderError("Duplicate or nonzero-origin VOP clock")
    steps = {b - a for a, b in zip(clocks, clocks[1:])}
    if len(steps) != 1 or min(steps) <= 0:
        raise HeaderError("Non-CFR VOP clock; interpolation is forbidden")
    step = next(iter(steps))
    if [r["picture_type"] for r in ordered] != [r["picture_type"] for r in frames]:
        raise HeaderError("Decoder presentation order does not match coded VOP types")
    tick = Fraction(container_time_base)
    if tick <= 0 or type(resolution) is not int or resolution <= 0:
        raise HeaderError("Invalid clock scale")
    timeline = []
    for index, (source, decoded) in enumerate(zip(ordered, frames)):
        if decoded.get("corrupt") is not False:
            raise HeaderError("Corrupt or unverified decoded frame")
        relative = index * tick
        timeline.append(dict(decoded_ordinal=index, coded_source_packet=source["packet_number"],
                             coded_source_byte_offset=source["byte_offset"],
                             coded_VOP_clock=source["clock"], picture_type=source["picture_type"],
                             decoder_original_pts=decoded["pts"], decoder_original_dts=decoded["dts"],
                             relative_AVI_time_numerator=relative.numerator,
                             relative_AVI_time_denominator=relative.denominator))
    return dict(frames=timeline, coded_clock_resolution=resolution, coded_clock_step=step,
                codec_frame_period=str(Fraction(step, resolution)),
                relative_AVI_frame_period=str(tick),
                clock_domain="coded_VOP_display_order_on_container_CFR_grid_relative_origin",
                AV_origin_verified=False, AV_alignment_verified=False,
                target_speaker_ROI_verified=False, training_ready=False)


def audit_packed_avi(raw, *, expected_sha256, expected_bytes, av_module=None):
    """Audit exact source bytes in memory. This is not a remote task controller."""
    if type(expected_bytes) is not int or len(raw) != expected_bytes or not 0 < len(raw) <= 512 * 1024**2:
        raise HeaderError("Source size mismatch or bound exceeded")
    actual_sha = hashlib.sha256(raw).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256) or actual_sha != expected_sha256:
        raise HeaderError("Source SHA mismatch")
    if av_module is None:
        import av as av_module
    parser = VOPClock()
    accounting = PackedAccounting()
    frames = []
    packets = []
    placeholder_packets = []
    last_records = []
    decoded_after_sentinel = 0
    with av_module.open(io.BytesIO(raw)) as container:
        if len(container.streams.video) != 1:
            raise HeaderError("Expected exactly one video stream")
        stream = container.streams.video[0]
        if stream.codec_context.name != "mpeg4" or stream.codec_context.codec_tag != "DX50":
            raise HeaderError("Expected original MPEG4 DX50 source")
        extra = stream.codec_context.extradata or b""
        if re.search(rb"DivX[0-9]+b[0-9]+p(?:\x00|$)", extra) is None:
            raise HeaderError("No explicit packed DivX identification")
        parser.feed(extra)
        if parser.vol is None:
            raise HeaderError("Missing VOL extradata")
        declared = stream.frames
        if type(declared) is not int or not 2 <= declared <= 100000:
            raise HeaderError("Unbounded AVI frame count")
        tick = Fraction(stream.time_base)
        if Fraction(stream.average_rate) != 1 / tick:
            raise HeaderError("AVI rate and time base disagree")
        if (stream.width, stream.height) != (parser.vol["width"], parser.vol["height"]):
            raise HeaderError("VOL/container geometry mismatch")

        def collect(decoded):
            for frame in decoded:
                if len(frames) >= declared + 1:
                    raise HeaderError("Unexpected excess decoded images")
                if (frame.width, frame.height) != (stream.width, stream.height):
                    raise HeaderError("Changing decoded geometry")
                frames.append(dict(pts=frame.pts, dts=frame.dts,
                                   picture_type=int(frame.pict_type), corrupt=bool(frame.is_corrupt)))

        for packet in container.demux(video=0):
            # Drain explicitly below. Do not ask a zero-size demux packet to
            # discard a coded B-VOP still buffered inside the packed decoder.
            if packet.size <= 0:
                continue
            if len(packets) >= declared:
                raise HeaderError("Excess source packets")
            number = len(packets) + 1
            payload = bytes(packet)
            if packet.is_corrupt:
                raise HeaderError("Corrupt source packet")
            records = parser.feed(payload, number)
            accounting.feed(records, number)
            if not any(code == 0xB6 for _, code, _ in start_units(payload)):
                if payload != b"\x7f" or number != 2:
                    raise HeaderError("Unexplained non-VOP packet")
                placeholder_packets.append(number)
            packets.append(dict(pts=packet.pts, dts=packet.dts))
            last_records = records
            collect(packet.decode())
        if len(packets) != declared or placeholder_packets != [2]:
            raise HeaderError("Original DivX packet accounting mismatch")
        if [r["pts"] for r in packets] != list(range(1, declared + 1)) or [r["dts"] for r in packets] != list(range(declared)):
            raise HeaderError("Unexpected source packet clock")
        expected_images = accounting.expected_images(declared)
        if len(parser.coded) != expected_images or parser.uncoded != accounting.uncoded_placeholders:
            raise HeaderError("Coded source images do not match exact packed accounting")
        pending_packed_tail = accounting.pending_reference_clock is not None
        if pending_packed_tail:
            # One byte contains no VOP and cannot create a new image. It only
            # causes FFmpeg to consume the already encoded pending tail VOP.
            sentinel = av_module.Packet(b"\x7f")
            sentinel.pts = declared + 1
            sentinel.dts = declared
            sentinel.time_base = stream.time_base
            before = len(frames)
            collect(stream.codec_context.decode(sentinel))
            decoded_after_sentinel = len(frames) - before
            if decoded_after_sentinel != 1:
                raise HeaderError("Packed-tail control did not expose exactly one pending image")
        collect(stream.codec_context.decode(None))
        timeline = match_presentation(parser.coded, frames, expected_images, tick, parser.vol["resolution"])
        geometry = dict(width=stream.width, height=stream.height)
    return dict(schema_version=1, source_sha256=actual_sha, source_bytes=len(raw),
                source_packet_count=len(packets), declared_AVI_packet_slots=declared,
                source_nonVOP_packets=placeholder_packets, source_packed_VOP_pairs=accounting.pairs,
                source_uncoded_placeholders=accounting.uncoded_placeholders,
                coded_image_count_from_exact_accounting=expected_images,
                relative_coded_image_duration=str(expected_images * tick),
                container_packet_slot_duration=str(declared * tick),
                source_coded_VOPs=len(parser.coded), source_uncoded_VOPs=parser.uncoded,
                decoded_images=len(frames), geometry=geometry, VOL=parser.vol,
                packed_tail_control_injected=pending_packed_tail,
                packed_tail_control_payload_hex="7f" if pending_packed_tail else None,
                pending_source_images_exposed=decoded_after_sentinel,
                coded_bitstream_images_fully_decoded=True,
                decoder_presentation_order_matches_VOP_types=True,
                contains_raw_media=True, original_media_modified=False,
                remote_media_audit_passed=False, **timeline)
