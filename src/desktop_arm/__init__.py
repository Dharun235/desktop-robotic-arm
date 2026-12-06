"""Desktop arm: MuJoCo simulation, planning and perception for a low-cost SO-101 arm."""

import logging

# Library code only logs; `runlog.start` adds a file handler. This keeps records out of
# stderr (and test output) when no run log is configured.
logging.getLogger(__name__).addHandler(logging.NullHandler())
