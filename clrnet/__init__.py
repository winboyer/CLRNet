import numpy as np

# Compatibility shim for older dependencies that still reference np.bool.
if 'bool' not in np.__dict__:
	np.bool = bool

from .ops import *
