"""The synthetic volumes, re-exported for the tests.

The generator moved to :mod:`aorta_branch.phantoms` in Phase 4, so the dashboard's synthetic
example can use it. ``import phantoms`` in a test still works and gives that same module, private
helpers included.
"""

import sys

from aorta_branch import phantoms as _phantoms

sys.modules[__name__] = _phantoms
