"""Official prealigned InsightFace pair bins, streamed in small CPU batches."""
from pathlib import Path
import pickle
import cv2
import numpy as np
from ..utils import sha256

PAIR_COUNTS = {"lfw": 6000, "cfp_fp": 7000, "agedb_30": 6000, "calfw":6000, "cplfw":6000}


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Some first-party bins serialize labels as a NumPy boolean array.
        # Permit only the NumPy data constructors, never arbitrary globals.
        allowed = {("numpy.core.multiarray","_reconstruct"):np.core.multiarray._reconstruct,
                   ("numpy","ndarray"):np.ndarray, ("numpy","dtype"):np.dtype,
                   ("numpy.core.multiarray","scalar"):np.core.multiarray.scalar}
        if (module,name) in allowed:
            return allowed[(module,name)]
        raise pickle.UnpicklingError(f"Executable pickle global is forbidden: {module}.{name}")


def decode_rgb(encoded):
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid encoded face image")
    if image.shape != (112,112,3):
        raise ValueError(f"Expected prealigned 112x112 face; received {image.shape}. No silent resizing/realignment.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class BinPairs:
    def __init__(self, path, name=None, expected_hash=None, decoded_info=None):
        self.path = Path(path)
        self.name = name or self.path.stem
        self.sha256 = sha256(self.path)
        if expected_hash and self.sha256 != expected_hash:
            raise ValueError(f"Benchmark hash mismatch: {self.path}")
        with self.path.open("rb") as stream:
            bins, labels = DataOnlyUnpickler(stream, encoding="bytes").load()
        if not isinstance(bins, (list,tuple)):
            raise ValueError("Verification images must be an ordered list")
        normalized_bins=[]
        for image in bins:
            if isinstance(image,bytes):
                normalized_bins.append(image)
            elif isinstance(image,np.ndarray) and image.dtype==np.uint8 and (image.ndim==1 or (image.ndim==2 and image.shape[1]==1)):
                normalized_bins.append(image.tobytes())
            else:
                raise ValueError("Verification images must contain encoded bytes or uint8 byte columns")
        bins=normalized_bins
        valid_labels=isinstance(labels,(list,tuple,np.ndarray)) and all(isinstance(label,(bool,np.bool_)) for label in labels)
        # These two official bins serialize strict binary 0/1 integers.
        # Preserve the old protocols' boolean contract and reject arbitrary
        # truthy values rather than silently interpreting them as targets.
        if self.name in ["calfw","cplfw"] and isinstance(labels,(list,tuple,np.ndarray)):
            valid_labels=all(isinstance(label,(bool,np.bool_,int,np.integer)) and label in [0,1] for label in labels)
        if not valid_labels:
            raise ValueError("Verification labels must be booleans")
        self.bins, self.labels = bins, np.asarray(labels, dtype=bool)
        self.decoded=None
        if decoded_info:
            cache=self.path.parent/decoded_info["filename"]
            if decoded_info["source_bin_sha256"]!=self.sha256 or sha256(cache)!=decoded_info["sha256"]:
                raise ValueError("Decoded benchmark cache provenance/hash mismatch")
            self.decoded=np.load(cache,mmap_mode="r",allow_pickle=False)
            if self.decoded.dtype!=np.uint8 or self.decoded.shape!=(len(bins),112,112,3):
                raise ValueError("Wrong decoded benchmark cache shape/dtype")
        if len(bins) != 2 * len(labels) or len(labels) != PAIR_COUNTS[self.name]:
            raise ValueError(f"Wrong pair/image count for standard {self.name} protocol")
        folds = np.array_split(np.arange(len(labels)), 10)
        if any(self.labels[f].sum() != len(f)//2 for f in folds):
            raise ValueError("Official fold balance/order is unexpected; inspect protocol before evaluating")

    def __len__(self):
        return len(self.bins)

    def batch(self, start, stop):
        if self.decoded is not None:
            return np.asarray(self.decoded[start:stop])
        return np.stack([decode_rgb(encoded) for encoded in self.bins[start:stop]])
