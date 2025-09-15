import numpy as np
from irsim.lib import register_behavior

@register_behavior("diff", "move_circle")
def beh_diff_orbit(ego_object, objects = None, **kwargs):
    R     = float(kwargs.get("R"))
    omega = float(kwargs.get("omega"))
    v = R * omega
    w = omega
    return np.array([[v], [w]], dtype=float)
