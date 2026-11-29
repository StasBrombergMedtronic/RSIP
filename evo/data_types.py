from typing import Dict, Tuple, List

import numpy as np
import numpy.typing as npt

TLBR = Tuple[int, int, int, int]  # top,left,bottom,right. behaves like range(), bottom and right indexes not included.
LTRB = Tuple[int, int, int, int]  # accidental implementation of TLBR. do not use in new places.
LRTB = Tuple[int, int, int, int]  # accidental implementation of TLBR. do not use in new places.

RotationMatrix = npt.NDArray

XYCoordinate = Tuple[int, int]
YXCoordinate = Tuple[int, int]
YXList = List[YXCoordinate]

Coordinate = Tuple[int, int]
CoordinateFloat = Tuple[float, float]
XYCoordinateFloat = Tuple[float, float]
YXCoordinateFloat = Tuple[float, float]
Shape = Tuple[int, int]  # height, width
SizeHW = Tuple[int, int]  # height, width
SizeWH = Tuple[int, int]  # width, height
RGBFrameShape = Tuple[int, int, int]  # height, width, channels
GrayFrameShape = Tuple[int, int]

FrameId = int

Color = Tuple[int, int, int]

FullColorFrame = np.ndarray
Skeleton = np.ndarray
ProbabilityMap = np.ndarray
Frame = np.ndarray
RGBFrame = np.ndarray
BGRFrame = np.ndarray
ColorFrame = np.ndarray  # Any color frame (rgb, bgr)
GrayFrame = np.ndarray  # 1 channel frame
MaskFrame = np.ndarray  # 1 channel frame with [0,1] values
AnyFrame = np.ndarray  # Any color (3 channel) or grayscale (1 channel) frame

Circles = 'circles'
Intervals = 'intervals'

XYZCoordinateFloat = Tuple[float, float, float]
ZYXCoordinateFloat = Tuple[float, float, float]

XYZCoordinateInt = Tuple[int, int, int]
ZYXCoordinateInt = Tuple[int, int, int]

DistanceStats = Tuple[float | str, float | str, float | str, float | str, float | str]  # (max, mean, std, p95, p99)
ZoneStats = Tuple[DistanceStats, DistanceStats]  # (fp_stats, fn_stats)
ExtraColumns = Dict[str, int]  # per-case columns a benchmark appends after its result columns
