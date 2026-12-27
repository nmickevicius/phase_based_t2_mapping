"""Variable projection shares its LM solver with the NLLS reference.

For each trial relaxation/off-resonance vector, the best complex amplitude
is solved exactly. Only three nonlinear parameters remain for LM.
"""

from .._optimization import varpro as varpro
