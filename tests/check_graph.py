"""Optional smoke test with the upstream OCTA-graph-extraction module on PYTHONPATH."""

import numpy as np
from faz_segmentation import get_faz_mask

from retina2cardio.segmentation.octa import graph_faz

y, x = np.indices((400, 400))
vessels = ((x % 11 == 0) | (y % 11 == 0)) & ((x - 200) ** 2 + (y - 200) ** 2 > 48**2)
mask, border = graph_faz(vessels, get_faz_mask)
assert mask is not None and mask[200, 200] and not (vessels & mask).any()
print("FAZ synthetic grid", mask.shape, "border", border, "pixels", mask.sum())
