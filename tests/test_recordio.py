import struct
import pytest
from ternary_arcface.data.recordio import MAGIC,unpack_record,unpack_image_record


def fragment(data,flag=0):
    return struct.pack("<II",MAGIC,len(data)|(flag<<29))+data+bytes((-len(data))%4)


def test_unfragmented_and_escaped_magic_records_match_original_payload():
    payload=b"abc"+struct.pack("<I",MAGIC)+b"defgh"
    assert unpack_record(fragment(payload))==payload
    escaped=fragment(b"abc",1)+fragment(b"defgh",3)
    assert unpack_record(escaped)==payload
    jpeg=b"\xff\xd8test image"
    header=struct.pack("<IfQQ",0,42.0,123,0)
    metadata,image=unpack_image_record(fragment(header+jpeg))
    assert image==jpeg
    assert metadata=={"label":42,"record_id":123}


@pytest.mark.parametrize("frame",[b"x",fragment(b"abc")[:-1],fragment(b"abc",2),fragment(b"abc",1),fragment(b"abc")+b"trailing",struct.pack("<II",0,1)+b"abcd"])
def test_corrupt_recordio_frames_are_rejected(frame):
    with pytest.raises(ValueError):
        unpack_record(frame)


def test_metadata_or_invalid_labels_are_not_training_images():
    for header in [struct.pack("<IfQQ",1,0,0,0),struct.pack("<IfQQ",0,float("nan"),0,0),struct.pack("<IfQQ",0,1.5,0,0)]:
        with pytest.raises(ValueError):
            unpack_image_record(fragment(header+b"\xff\xd8data"))
