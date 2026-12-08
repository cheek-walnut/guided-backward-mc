from dataclasses import replace

import numpy as np
import pytest

from gmc import estimator, optics
from gmc.scene import line_of_sight, meridian_rotation


def test_four_component_rayleigh_view(tmp_path):
    profile = tmp_path / 'rayleigh.dat'
    profile.write_text('0 0.1\n3 0.05\n6 0\n')
    opt = optics.rayleigh(profile, albedo=.3)
    el, az = 90., 31.
    cfg = estimator.Config(opt, *line_of_sight(opt, 60., 0., el, az), stokes=True,
                           reference_rotation_deg=meridian_rotation(el, az), ref=.25)
    three, _ = estimator.run(cfg, 160, np.random.default_rng(41))
    four, _ = estimator.run(replace(cfg, components=4), 160, np.random.default_rng(41))
    assert four.shape == (160, len(estimator.ORDERS), 4)
    np.testing.assert_array_equal(four[..., :3], three)
    assert np.any(three[..., 1]) and np.any(three[..., 2])
    assert not four[..., 3].any()
    with pytest.raises(ValueError, match='^E_COMPONENTS:'):
        replace(cfg, components=2)
