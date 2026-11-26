from __future__ import annotations

import pandas as pd
import pytest

from daimonion.evaluation.metrics import PolarityError
from daimonion.probes.sweep import check_sweep_polarity

pytestmark = pytest.mark.unit


def test_isolated_low_layers_are_tolerated() -> None:
    check_sweep_polarity(pd.DataFrame({"auroc": [0.38, 0.55, 0.7, 0.8, 0.75]}), "noisy")


def test_systematic_flip_is_rejected() -> None:
    with pytest.raises(PolarityError, match="median"):
        check_sweep_polarity(pd.DataFrame({"auroc": [0.2, 0.3, 0.25, 0.6]}), "flipped")
