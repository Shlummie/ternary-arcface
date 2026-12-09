from itertools import product
import numpy as np
import pytest
from ternary_arcface.packing.codes import pack_base3,unpack_base3,pack_2bit,unpack_2bit


def test_all_243_base3_bytes_are_exact_and_unique():
    tuples=np.array(list(product([-1,0,1],repeat=5)),dtype=np.int8)
    encoded=pack_base3(tuples.reshape(-1))
    assert len(encoded)==243 and len(set(encoded))==243
    np.testing.assert_array_equal(unpack_base3(encoded,tuples.size).reshape(-1,5),tuples)


@pytest.mark.parametrize("count",[0,1,2,3,4,5,6,31,32,33,127,128,129,10000])
@pytest.mark.parametrize("pack,unpack",[(pack_base3,unpack_base3),(pack_2bit,unpack_2bit)])
def test_roundtrip_nondivisible_lengths(count,pack,unpack):
    codes=np.random.default_rng(3).integers(-1,2,count,dtype=np.int8)
    np.testing.assert_array_equal(unpack(pack(codes),count),codes)


def test_rejects_invalid_codes_and_bytes():
    for value in [np.array([2]),np.array([1.0]),np.array([np.nan])]:
        with pytest.raises(ValueError):
            pack_base3(value)
    with pytest.raises(ValueError):
        unpack_base3(bytes([243]),5)
    with pytest.raises(ValueError):
        unpack_2bit(bytes([255]),4)
    with pytest.raises(ValueError):
        unpack_base3(bytes([0]),1)  # Noncanonical padding.
    with pytest.raises(ValueError):
        unpack_base3(b"",1)
