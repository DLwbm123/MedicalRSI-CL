import os
import random
import runpy
import sys

import numpy as np
import torch
from support import seed

rank = int(os.environ["LOCAL_RANK"])
os.environ["TRITON_CACHE_DIR"] += "-" + str(rank)
value = seed(os.environ["STAGE"], os.environ["ROUND"], "trainer", rank)
random.seed(value)
np.random.seed(value)
torch.manual_seed(value)
torch.cuda.manual_seed_all(value)
if sys.argv[1] == "warmstart":
    # The shared sample permutation must be identical across DDP ranks.
    sys.argv.extend(["--seed", "20261207"])
runpy.run_module("medicalrsi.trainer", run_name="__main__")
