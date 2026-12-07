"""Desktop arm: say or click what to move and where; an SO-101 arm picks and places it."""

import logging

# Library code only logs; `runlog.start` adds a file handler. This keeps records out of
# stderr (and test output) when no run log is configured.
logging.getLogger(__name__).addHandler(logging.NullHandler())
