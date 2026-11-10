"""Spatial intake of sealed, resized IEMOCAP JPEG previews; never a time map.

The legacy frame number is a producer decode counter. JPEG coordinate projection
is conservative geometry only, not recovery of original pixels or a coded frame.
"""
from fractions import Fraction
from pathlib import Path
import hashlib
import io
import json
import math
import re
import zipfile
import numpy as np
from PIL import Image

PROTOCOL = 'iemocap_legacy_preview_geometry_diagnostic_v1'
PRODUCER_SHA256 = '54b66682005d44f351892fe6f8a251f25d2a7b1335790cfbd5f47cd0525ba1d2'
MAX_JPEG_BYTES = 256 * 1024
MAX_ZIP_BYTES = 32 * 1024 * 1024
DIALOG = r'Ses0[1-5][FM]_(?:impro|script)[0-9]+(?:[ab]|_[0-9]+[ab]?)?'
SOURCE_KEYS = {'member', 'bytes', 'sha256', 'geometry'}
ROW_KEYS = {'path', 'bytes', 'sha256', 'zip_file', 'contains_raw_media'}

class PreviewGeometryError(ValueError):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8'))


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise PreviewGeometryError('Exact SHA256 required')
    return value


def _int(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise PreviewGeometryError('Bounded integer required')
    return value


def build_reference(source, row, *, camera, inventory_sha256, camera_binding_sha256):
    if not isinstance(source, dict) or set(source) != SOURCE_KEYS or not isinstance(row, dict) or set(row) != ROW_KEYS:
        raise PreviewGeometryError('Explicit source and sealed inventory row required')
    match = re.fullmatch(r'IEMOCAP_full_release/Session([1-5])/dialog/avi/DivX/(' + DIALOG + r')\.avi', source['member'])
    if not match or match[1] != match[2][4]:
        raise PreviewGeometryError('Original AVI member or session differs')
    dialog = match[2]
    image = re.fullmatch(re.escape(dialog) + r'/frame_([0-9]{8})\.jpg', row['path'])
    if not image or row['zip_file'] != 'private_previews_session' + match[1] + '.zip':
        raise PreviewGeometryError('Preview ZIP/member does not match exact source')
    if source['geometry'] != {'width': 720, 'height': 480} or any(type(x) is not int for x in source['geometry'].values()):
        raise PreviewGeometryError('Only audited native geometry is supported')
    if camera not in ('left', 'right') or row['contains_raw_media'] is not True:
        raise PreviewGeometryError('Explicit camera and raw-media classification required')
    _int(source['bytes'], 1, 128 * 1024 * 1024)
    _int(row['bytes'], 1, MAX_JPEG_BYTES)
    for x in (source['sha256'], row['sha256'], inventory_sha256, camera_binding_sha256):
        _sha(x)
    width, height = source['geometry']['width'], source['geometry']['height']
    scale = min(Fraction(1), Fraction(640, max(width, height)))
    pw, ph = round(width * scale), round(height * scale)
    x0 = 0 if camera == 'left' else 360
    native = [x0, 120, x0 + 360, 360]
    edges = [Fraction(native[0] * pw, width), Fraction(120 * ph, height), Fraction(native[2] * pw, width), Fraction(360 * ph, height)]
    tile = [math.floor(edges[0]), math.floor(edges[1]), math.ceil(edges[2]), math.ceil(edges[3])]
    return dict(protocol=PROTOCOL, dialog_id=dialog, camera=camera, source=source.copy(), preview_inventory_row=row.copy(), preview_inventory_sha256=inventory_sha256, camera_binding_sha256=camera_binding_sha256, legacy_producer_sha256=PRODUCER_SHA256, producer_decode_count=int(image[1]), producer_decode_count_is_coded_ordinal=False, coded_ordinal=None, source_AVI_time=None, preview_geometry={'width': pw, 'height': ph}, preview_edge_scales={'x': str(Fraction(pw, width)), 'y': str(Fraction(ph, height))}, native_camera_xyxy=native, fractional_preview_camera_xyxy=[str(x) for x in edges], integer_preview_tile_xyxy=tile, tile_contains_conservative_boundary_context=True, pixelwise_inverse_of_lossy_preview=False, manual_head_annotation_completed=False, AV_origin_verified=False, AV_alignment_verified=False, target_ROI_verified=False, training_ready=False, dispatch_allowed=False, contains_raw_media=True)


def _fixed(reference, expected_reference_sha256):
    if canonical_sha256(reference) != _sha(expected_reference_sha256):
        raise PreviewGeometryError('Reference differs from external fixed fingerprint')
    try:
        rebuilt = build_reference(reference['source'], reference['preview_inventory_row'], camera=reference['camera'], inventory_sha256=reference['preview_inventory_sha256'], camera_binding_sha256=reference['camera_binding_sha256'])
    except (KeyError, TypeError) as error:
        raise PreviewGeometryError('Incomplete fixed reference') from error
    if rebuilt != reference:
        raise PreviewGeometryError('Geometry, producer lineage, or non-promotion fields changed')


def decode_preview_bytes(data, *, reference, expected_reference_sha256):
    _fixed(reference, expected_reference_sha256)
    row = reference['preview_inventory_row']
    if not isinstance(data, bytes) or len(data) != row['bytes'] or sha256(data) != row['sha256']:
        raise PreviewGeometryError('Sealed raw JPEG bytes differ')
    try:
        with Image.open(io.BytesIO(data)) as image:
            geometry = reference['preview_geometry']
            if image.format != 'JPEG' or image.mode != 'RGB' or image.size != (geometry['width'], geometry['height']) or image.getexif().get(274, 1) != 1:
                raise PreviewGeometryError('JPEG format, native preview geometry, or orientation differs')
            image.load()
            return np.array(image, dtype=np.uint8, copy=True)
    except (OSError, SyntaxError) as error:
        raise PreviewGeometryError('Unreadable JPEG') from error


def load_preview_rgb(zip_path, *, reference, expected_reference_sha256):
    _fixed(reference, expected_reference_sha256)
    path = Path(zip_path)
    row = reference['preview_inventory_row']
    before = path.stat()
    if path.name != row['zip_file'] or not 0 < before.st_size <= MAX_ZIP_BYTES:
        raise PreviewGeometryError('Wrong or oversized sealed preview ZIP')
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            names = [i.filename.casefold() for i in infos]
            if len(infos) > 1000 or len(names) != len(set(names)):
                raise PreviewGeometryError('Duplicate or unbounded ZIP directory')
            info = archive.getinfo(row['path'])
            if info.is_dir() or info.flag_bits & 1 or info.file_size != row['bytes'] or info.compress_size <= 0 or info.file_size > info.compress_size * 100:
                raise PreviewGeometryError('ZIP member size or compression differs')
            with archive.open(info) as member:
                data = member.read(MAX_JPEG_BYTES + 1)
    except (KeyError, zipfile.BadZipFile, RuntimeError) as error:
        raise PreviewGeometryError('Invalid sealed ZIP member or CRC') from error
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise PreviewGeometryError('Preview ZIP changed during read')
    return decode_preview_bytes(data, reference=reference, expected_reference_sha256=expected_reference_sha256)


def camera_tile(rgb, *, reference, expected_reference_sha256, expected_preview_RGB_sha256):
    _fixed(reference, expected_reference_sha256)
    g = reference['preview_geometry']
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (g['height'], g['width'], 3):
        raise PreviewGeometryError('Decoded original preview RGB shape differs')
    if sha256(rgb.tobytes()) != _sha(expected_preview_RGB_sha256):
        raise PreviewGeometryError('Decoded preview differs from independently fixed RGB fingerprint')
    x1, y1, x2, y2 = reference['integer_preview_tile_xyxy']
    tile = np.ascontiguousarray(rgb[y1:y2, x1:x2])
    return tile, dict(reference_sha256=expected_reference_sha256, preview_RGB_sha256=sha256(rgb.tobytes()), tile_RGB_sha256=sha256(tile.tobytes()), tile_shape=list(tile.shape), resampled=False, coded_ordinal=None, source_AVI_time=None, manual_head_annotation_completed=False, target_ROI_verified=False, training_ready=False)


def project_manual_tile_box(box, *, reference, expected_reference_sha256):
    """Conservative edge projection only; does not assert a human reviewed this box."""
    _fixed(reference, expected_reference_sha256)
    if not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box):
        raise PreviewGeometryError('Four integer tile edges required')
    tx1, ty1, tx2, ty2 = reference['integer_preview_tile_xyxy']
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= tx2-tx1 and 0 <= y1 < y2 <= ty2-ty1):
        raise PreviewGeometryError('Manual box is outside preview tile')
    pw, ph = reference['preview_geometry']['width'], reference['preview_geometry']['height']
    full = [x1+tx1, y1+ty1, x2+tx1, y2+ty1]
    mapped = [math.floor(Fraction(full[0]*720, pw)), math.floor(Fraction(full[1]*480, ph)), math.ceil(Fraction(full[2]*720, pw)), math.ceil(Fraction(full[3]*480, ph))]
    cx, cy, _, _ = reference['native_camera_xyxy']
    local = [mapped[0]-cx, mapped[1]-cy, mapped[2]-cx, mapped[3]-cy]
    if not (0 <= local[0] < local[2] <= 360 and 0 <= local[1] < local[3] <= 240):
        raise PreviewGeometryError('Conservative projection crosses camera boundary; no clipping')
    return dict(reference_sha256=expected_reference_sha256, manual_preview_tile_xyxy=box.copy(), manual_full_preview_xyxy=full, conservative_native_camera_xyxy=local, spatial_geometry_only=True, actual_manual_review_attested=False, pixelwise_inverse_of_lossy_preview=False, coded_ordinal=None, source_AVI_time=None, target_ROI_verified=False, training_ready=False)