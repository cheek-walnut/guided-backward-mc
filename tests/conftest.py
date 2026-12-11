from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1] / 'examples' / 'layers'
WL, ALBEDO = 0, 0.3


@pytest.fixture(scope="session")
def opt():
    from gmc import optics
    return optics.load(TREE, WL, ALBEDO)


@pytest.fixture
def small_guide_grid(monkeypatch):
    """Keep nonuniform solid angles and all four grid axes for quick guide tests."""
    from gmc import guide
    monkeypatch.setattr(guide, 'EL_EDGES', np.array([-90., -30., -5., 0., 5., 30., 90.]))
    monkeypatch.setattr(guide, 'N_AZ', 3)
    monkeypatch.setattr(guide, 'H_NODES', np.array([0., 5., 20., 50., 80.]))
    monkeypatch.setattr(guide, 'CHI_NODES', np.deg2rad(np.arange(84., 123., 3.)))


@pytest.fixture(scope='module')
def guide(opt):
    """Reproducible positive radiance and moment tables on the full direction grid."""
    from gmc.guide import Guide

    field = Guide(opt)
    rng = np.random.default_rng(913)
    field.L[:] = rng.uniform(0.5e-5, 1.5e-5, field.L.shape)
    field.C[:] = rng.uniform(0.5e-5, 1.5e-5, field.C.shape)
    return field
