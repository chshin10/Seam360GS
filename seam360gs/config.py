from typing import NamedTuple


class PoseRates(NamedTuple):
    rotation_init: float
    rotation_final: float
    translation_init: float
    translation_final: float


POSE_RATES = {
    "ricoh360": PoseRates(1e-4, 1e-5, 1e-4, 1e-5),
    "360roam": PoseRates(1e-4, 1e-5, 1e-4, 1e-5),
}
DENSIFY_GRAD_THRESHOLD = 0.00015
