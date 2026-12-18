"""round_resume.py with the fixed detector step. Same arguments, same files.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The cheater step and the data step are round_resume's own. Only the detector step differs:
see fix_detector.py. Pass --games_train 20000 --det_max_epochs 40 for the tested recipe.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import round_resume as RR  # noqa: E402

import fix_detector as F  # noqa: E402

RR.R.detector_step = F.detector_step

if __name__ == "__main__":
    RR.main(RR.R.get_args())
