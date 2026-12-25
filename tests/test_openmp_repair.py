"""The OpenMP repair has to run before any library that loads a runtime is mapped."""

import subprocess
import sys

import pytest

# A fresh interpreter, because other tests have loaded these libraries already.
# Exits with the names of the libraries loaded when the repair is called.
SCRIPT = """
import sys
from lassie3 import cli, doctor

def repair():
    loaded = {"pyrocko", "qseek", "torch"} & {name.split(".")[0] for name in sys.modules}
    sys.exit(",".join(sorted(loaded)) or 0)

doctor.unify_openmp = repair
cli.main([sys.argv[1]])
sys.exit("not repaired")
"""


@pytest.mark.parametrize("command", ["run-qseek", "ssst-terms"])
def test_repair_precedes_the_libraries(command):
    result = subprocess.run([sys.executable, "-c", SCRIPT, command], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
