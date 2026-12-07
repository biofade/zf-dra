# -*- coding: utf-8 -*-
"""R15: redraw Figures 1, 4 and 7 at 16.5 cm with legible lettering, then swap them in."""
import io
import os
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = os.path.dirname(os.path.abspath(__file__))
PKG = BASE
D = os.path.join(BASE, "data")
CODE = BASE
