from enum import Enum


class EndpointMethod(Enum):
    SKEL = "skel"
    LOCAL_MAX_DIST = "local_max_dist"

class TargetMethod(Enum):
    THICK_TUBES = "thich_tubes"
    LUNG_SEG = "lung_seg"
    LUNG_AND_DIST = "lung_and_dist"

class VelocityInSeg(Enum):
    HU = "hu"
    DIST_FROM_BOUNDARY = "dist_from_boundary"

class SliceCenteringMethod(Enum):
    ONLY_CENTRAL_COMPONENT = "only_central_component"
    ALL_COMPONENTS = "all_components"

class SliceCenteringIntensity(Enum):
    BRIGHT = "bright"
    DARK = "dark"
