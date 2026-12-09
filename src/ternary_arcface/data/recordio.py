"""Bounded little-endian DMLC RecordIO framing and MXNet image headers.

Reference: dmlc-core/src/recordio.cc and MXNet 1.7 mxnet/recordio.py.
This parser handles escaped magic fragments, and never executes serialized code.
"""
import struct
import math

MAGIC=0xCED7230A
MAX_RECORD=256*1024


def unpack_record(frame):
    position=0
    parts=[]
    started=False
    while position<len(frame):
        if position+8>len(frame):
            raise ValueError("Truncated RecordIO framing header")
        magic,encoded=struct.unpack_from("<II",frame,position)
        flag,length=encoded>>29,encoded&((1<<29)-1)
        position+=8
        if magic!=MAGIC or flag not in [0,1,2,3] or length>MAX_RECORD:
            raise ValueError("Invalid or oversized RecordIO fragment")
        padded=(length+3)&~3
        if position+padded>len(frame):
            raise ValueError("Truncated RecordIO payload")
        if not started and flag not in [0,1] or started and flag not in [2,3]:
            raise ValueError("Invalid RecordIO fragment sequence")
        if started:
            parts.append(struct.pack("<I",MAGIC))
        parts.append(frame[position:position+length])
        position+=padded
        if flag in [0,3]:
            if position!=len(frame):
                raise ValueError("Unexpected trailing bytes after RecordIO record")
            record=b"".join(parts)
            if len(record)>MAX_RECORD:
                raise ValueError("Oversized reconstructed RecordIO record")
            return record
        started=True
    raise ValueError("Incomplete RecordIO record")


def unpack_image_record(frame):
    record=unpack_record(frame)
    if len(record)<24:
        raise ValueError("Truncated MXNet image header")
    flag,label,record_id,record_id2=struct.unpack_from("<IfQQ",record)
    if flag!=0 or not math.isfinite(label) or label<0 or not label.is_integer() or record_id2!=0:
        raise ValueError("Expected scalar-label training image, not metadata")
    image=record[24:]
    if not image.startswith((b"\xff\xd8",b"\x89PNG\r\n\x1a\n")):
        raise ValueError("Training record does not contain a JPEG/PNG image")
    return {"label":int(label),"record_id":record_id},image
