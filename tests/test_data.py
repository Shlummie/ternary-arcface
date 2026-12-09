import io
import pickle
import cv2
import numpy as np
import pytest
from ternary_arcface.data.verification import decode_rgb, DataOnlyUnpickler, BinPairs


def test_rgb_channel_order_and_no_implicit_resize():
    bgr = np.zeros((112,112,3),dtype=np.uint8)
    bgr[:]=[10,20,200]
    ok,encoded = cv2.imencode(".png",bgr)
    assert ok
    rgb = decode_rgb(encoded.tobytes())
    np.testing.assert_array_equal(rgb[0,0],[200,20,10])
    ok,encoded = cv2.imencode(".png",bgr[:32,:32])
    with pytest.raises(ValueError,match="prealigned"):
        decode_rgb(encoded.tobytes())


def test_restricted_pickle_does_not_execute_globals():
    with pytest.raises(pickle.UnpicklingError,match="forbidden"):
        DataOnlyUnpickler(io.BytesIO(pickle.dumps(eval))).load()
    data = ([b"test"],[True])
    assert DataOnlyUnpickler(io.BytesIO(pickle.dumps(data,protocol=4))).load() == data
    labels = np.array([True,False],dtype=bool)
    loaded = DataOnlyUnpickler(io.BytesIO(pickle.dumps(labels,protocol=4))).load()
    np.testing.assert_array_equal(loaded,labels)


@pytest.mark.parametrize("label",[2,-1,"1",1.0])
def test_fresh_bins_reject_nonbinary_or_wrong_type_labels(tmp_path,label):
    path=tmp_path/"calfw.bin"
    path.write_bytes(pickle.dumps(([b"fixture"]*12000,[label]+[0,1]*2999+[0])))
    with pytest.raises(ValueError,match="labels must be booleans"):
        BinPairs(path,"calfw")


def test_fresh_integer_binary_labels_preserve_exact_fold_order(tmp_path):
    labels=[1]*300+[0]*300
    path=tmp_path/"calfw.bin"
    path.write_bytes(pickle.dumps(([b"fixture"]*12000,labels*10)))
    dataset=BinPairs(path,"calfw")
    assert dataset.labels.dtype==np.bool_ and len(dataset.labels)==6000
    np.testing.assert_array_equal(dataset.labels,np.asarray(labels*10,dtype=bool))
