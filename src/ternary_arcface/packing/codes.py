"""Actual ternary storage. All packing is lossless on integer {-1,0,+1} codes.

Digits map -1->0, 0->1, +1->2, least significant digit first. Padding
digits represent zero codes (digit 1), and unpacking checks their validity.
"""
import numpy as np


def checked_codes(codes):
    codes=np.asarray(codes)
    if not np.issubdtype(codes.dtype,np.integer) or not np.isin(codes,[-1,0,1]).all():
        raise ValueError("Ternary codes must be integers in {-1,0,+1}")
    return codes.astype(np.int8,copy=False).reshape(-1)


def pack_base3(codes):
    codes=checked_codes(codes)
    digits=(codes.astype(np.int16)+1).astype(np.uint8)
    digits=np.pad(digits,(0,(-len(digits))%5),constant_values=1)
    powers=np.array([1,3,9,27,81],dtype=np.uint16)
    return (digits.reshape(-1,5).astype(np.uint16)*powers).sum(axis=1).astype(np.uint8).tobytes()


def unpack_base3(payload,count):
    if count<0 or len(payload)!=(count+4)//5:
        raise ValueError("Packed byte count does not match ternary element count")
    values=np.frombuffer(payload,dtype=np.uint8)
    if np.any(values>=243):
        raise ValueError("Invalid base-3 byte (must be <243)")
    powers=np.array([1,3,9,27,81],dtype=np.uint16)
    digits=((values[:,None].astype(np.uint16)//powers)%3).astype(np.int8).reshape(-1)
    if np.any(digits[count:]!=1):
        raise ValueError("Noncanonical ternary padding")
    return digits[:count]-1


def pack_2bit(codes):
    codes=checked_codes(codes)
    digits=(codes.astype(np.int16)+1).astype(np.uint8)
    digits=np.pad(digits,(0,(-len(digits))%4),constant_values=1)
    shifts=np.array([0,2,4,6],dtype=np.uint8)
    return (digits.reshape(-1,4)<<shifts).sum(axis=1).astype(np.uint8).tobytes()


def unpack_2bit(payload,count):
    if count<0 or len(payload)!=(count+3)//4:
        raise ValueError("Packed byte count does not match ternary element count")
    values=np.frombuffer(payload,dtype=np.uint8)
    shifts=np.array([0,2,4,6],dtype=np.uint8)
    digits=((values[:,None]>>shifts)&3).astype(np.int8).reshape(-1)
    if np.any(digits==3) or np.any(digits[count:]!=1):
        raise ValueError("Invalid two-bit ternary digit or padding")
    return digits[:count]-1
