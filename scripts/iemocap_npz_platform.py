"""Normalize only ZIP creator-OS metadata, accepting solely an existing fixed SHA.

No file writes or manifest changes. Payloads/CRC/compression bytes stay intact.
"""
import hashlib,io,re,struct,zipfile
NAMES=['audio.npy','sample_rate.npy','metadata_json.npy']
MAX_BYTES=2*1024**2


def normalize_to_locked_sha(data,wanted_sha):
    if type(data) is not bytes or not 0<len(data)<=MAX_BYTES or re.fullmatch('[0-9a-f]{64}',str(wanted_sha)) is None:
        raise ValueError('Bounded NPZ and existing exact SHA required')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos=archive.infolist()
        if (archive.comment or [x.filename for x in infos]!=NAMES or any(x.flag_bits&1 or x.is_dir() for x in infos)
                or sum(x.file_size for x in infos)>MAX_BYTES or archive.testzip() is not None):
            raise ValueError('Exact safe audio NPZ schema and CRC required')
        original={x.filename:archive.read(x) for x in infos};position=archive.start_dir
    result=bytearray(data);changes=[]
    for info in infos:
        if data[position:position+4]!=b'PK\x01\x02' or position+46>len(data):raise ValueError('Invalid original central directory')
        creator=data[position+5]
        if creator not in (0,3) or creator!=info.create_system:raise ValueError('Only observed Windows/Unix creator metadata is eligible')
        if creator!=0:result[position+5]=0;changes.append(position+5)
        name,extra,comment=struct.unpack_from('<HHH',data,position+28)
        position+=46+name+extra+comment
    result=bytes(result)
    if hashlib.sha256(result).hexdigest()!=wanted_sha:raise ValueError('Creator-only normalization does not equal original locked SHA')
    with zipfile.ZipFile(io.BytesIO(result)) as archive:
        if archive.testzip() is not None or any(x.create_system!=0 for x in archive.infolist()):raise ValueError('Normalized container invalid')
        if {x.filename:archive.read(x) for x in archive.infolist()}!=original:raise ValueError('Any original NPY payload changed')
    return result,dict(changed_byte_offsets=changes,changed_bytes=len(changes),original_payloads_identical=True,original_locked_sha256=wanted_sha,
        scientific_promotion_allowed=False,normalization_kind='ZIP_central_directory_creator_OS_only')
