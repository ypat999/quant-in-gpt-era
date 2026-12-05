# -*- coding: utf-8 -*-
# Compatibility entry; implementation moved to strategies\legacy/2.4.1peter_lynch_strategy.py.
from pathlib import Path
import runpy, sys
_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / 'src'
if str(_ROOT) not in sys.path: sys.path.insert(0, str(_ROOT))
if str(_SRC) not in sys.path: sys.path.insert(0, str(_SRC))
if __name__ == '__main__':
    runpy.run_path(str(_ROOT / 'strategies' / 'legacy' / '2.4.1peter_lynch_strategy.py'), run_name='__main__')
