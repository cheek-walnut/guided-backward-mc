"""Paired per-path checks for the symbolic and chunked Dr.Jit zones megakernel."""
from dataclasses import replace
import os
import platform
import sys

import numpy as np
import pytest

if os.environ.get('GMC_REQUIRE_DRJIT') == '1':
    import drjit as dr
else:
    dr = pytest.importorskip('drjit')

# Load the optional dependency before importing tracer modules.
# ruff: noqa: E402
from gmc import estimator
from gmc.scene import line_of_sight
from gmc_drjit.zones import sampling
from gmc_drjit.zones.estimator import DEFAULT_LOOP, Tracer


@pytest.fixture(scope='module')
def llvm_threads():
    if not dr.has_backend(dr.JitBackend.LLVM):
        if os.environ.get('GMC_REQUIRE_DRJIT') == '1':
            pytest.fail('LLVM unavailable')
        pytest.skip('LLVM unavailable')
    prev = dr.thread_count()
    dr.set_thread_count(4)
    try:
        yield
    finally:
        dr.set_thread_count(prev)


def config(opt, guide, sza):
    sun, x0, d0 = line_of_sight(opt, sza)
    ref = float(guide.radiance(x0[None], d0[None], sun)[0])
    return estimator.Config(opt, sun, x0, d0, guide=guide, ref=ref, floor=ref * 1e-3)


WF_RTOL_REORDERED = 1e-3


def _cfg_block_widths(cfg):
    widths = [cfg.nodes, cfg.nodes + 1]
    if cfg.guide is not None:
        widths.append(12)
    return tuple(dict.fromkeys(widths))


def assert_lane_byte_exact(scores_a, stats_a, scores_b, stats_b):
    assert scores_a.shape == scores_b.shape and scores_a.dtype == scores_b.dtype == np.float32
    assert np.isfinite(scores_a).all() and np.isfinite(scores_b).all()
    assert scores_a.any()  # all-zero scores would agree whatever the loops do
    assert stats_a['segments'] == stats_b['segments']
    assert stats_a['events'] == stats_b['events'] == stats_b['segments']
    assert np.ascontiguousarray(scores_a).tobytes() == np.ascontiguousarray(scores_b).tobytes()


def assert_paired_close(scores_a, stats_a, scores_b, stats_b, *, rtol=1e-5):
    assert scores_a.shape == scores_b.shape and scores_a.dtype == scores_b.dtype == np.float32
    assert np.isfinite(scores_a).all() and np.isfinite(scores_b).all()
    assert scores_a.any()  # all-zero scores would agree whatever the loops do
    assert stats_a['segments'] == stats_b['segments']
    assert stats_a['events'] == stats_b['events'] == stats_b['segments']
    a = scores_a.astype(np.float64)
    b = scores_b.astype(np.float64)
    both_zero = (a == 0.0) & (b == 0.0)
    denom = np.where(both_zero, 1.0, np.maximum(np.abs(a), np.abs(b)))
    rel = np.where(both_zero, 0.0, np.abs(a - b) / denom)
    max_rel = float(rel.max()) if rel.size else 0.0
    assert max_rel <= rtol, f'max per-path relative diff {max_rel:.3e} > {rtol:.3e}'


def assert_paired_wavefront(tr, wf_scores, wf_stats, mode_scores, mode_stats):
    if sampling.block_sum_order_matches(tr.B, _cfg_block_widths(tr.cfg)):
        assert_lane_byte_exact(wf_scores, wf_stats, mode_scores, mode_stats)
        return 'byte'
    assert_paired_close(wf_scores, wf_stats, mode_scores, mode_stats, rtol=WF_RTOL_REORDERED)
    return 'rtol'


@pytest.mark.parametrize('sza,paths', [(96., 512), (102., 512), (108., 16384)])
def test_paired_guided(llvm_threads, opt, guide, sza, paths):
    cfg = config(opt, guide, sza)
    tr = Tracer(cfg)
    wf_scores, wf_stats = tr.run(paths, 4099, 37, loop='wavefront')
    sym_scores, sym_stats = tr.run(paths, 4099, 37, loop='symbolic')
    assert_paired_wavefront(tr, wf_scores, wf_stats, sym_scores, sym_stats)
    if sza == 108.:
        chk_scores, chk_stats = tr.run(paths, 4099, 37, loop='chunked:6')
        assert_paired_wavefront(tr, wf_scores, wf_stats, chk_scores, chk_stats)
        assert_lane_byte_exact(sym_scores, sym_stats, chk_scores, chk_stats)


@pytest.mark.parametrize('sza,nodes,guide_orders', [(96., 16, None), (102., 8, None), (108., 16, 1)])
def test_paired_unguided_and_variants(llvm_threads, opt, guide, sza, nodes, guide_orders):
    if guide_orders is None:
        sun, x0, d0 = line_of_sight(opt, sza)
        cfg = estimator.Config(opt, sun, x0, d0, guide=None, nodes=nodes, ref=0.25)
    else:
        cfg = replace(config(opt, guide, sza), guide_orders=guide_orders)
    tr = Tracer(cfg)
    paths = 16384 if sza == 108. else 512
    wf_scores, wf_stats = tr.run(paths, 7123, 11, loop='wavefront')
    sym_scores, sym_stats = tr.run(paths, 7123, 11, loop='symbolic')
    assert_paired_wavefront(tr, wf_scores, wf_stats, sym_scores, sym_stats)


@pytest.mark.parametrize('limit', [1, 2])
def test_max_events_exceeded_matches(llvm_threads, opt, guide, limit):
    cfg = replace(config(opt, guide, 102.), max_events=limit)
    tr = Tracer(cfg)
    with pytest.raises(RuntimeError, match=f'still alive after max_events={limit}') as exc_wf:
        tr.run(512, 91, 5, loop='wavefront')
    with pytest.raises(RuntimeError, match=f'still alive after max_events={limit}') as exc_sym:
        tr.run(512, 91, 5, loop='symbolic')
    with pytest.raises(RuntimeError, match=f'still alive after max_events={limit}') as exc_chk:
        tr.run(512, 91, 5, loop='chunked:1')
    assert str(exc_wf.value) == str(exc_sym.value) == str(exc_chk.value)


def test_broadcast_offset_and_per_path_scales(llvm_threads, opt, guide):
    cfg = config(opt, guide, 96.)
    tr = Tracer(cfg)
    B = tr.B

    # 1) Explicit count + offset splitting on width-1 inputs
    n = 512
    full_sym, full_stats = tr.run_rays(tr.up0, tr.h0, tr.d0, cfg.ref, 811, 29,
                                       floor=cfg.floor, count=n, loop='symbolic')
    full_wf, wf_stats = tr.run_rays(tr.up0, tr.h0, tr.d0, cfg.ref, 811, 29,
                                    floor=cfg.floor, count=n, loop='wavefront')
    assert_paired_wavefront(tr, full_wf, wf_stats, full_sym, full_stats)

    half = n // 2
    p0, s0 = tr.run_rays(tr.up0, tr.h0, tr.d0, cfg.ref, 811, 29,
                         floor=cfg.floor, count=half, loop='symbolic')
    p1, s1 = tr.run_rays(tr.up0, tr.h0, tr.d0, cfg.ref, 811, 29 + half,
                         floor=cfg.floor, count=half, loop='symbolic')
    assert_lane_byte_exact(full_sym, full_stats, np.concatenate([p0, p1]),
                           dict(segments=s0['segments'] + s1['segments'],
                                events=s0['events'] + s1['events']))

    # 2) Per-path directions and ref with implicit floor (floor=None) and width-1 up, h
    m = 128
    views = [line_of_sight(opt, 96., view_el=e, view_az=a)[2]
             for e, a in ((8., 0.), (45., 90.), (-3., 40.), (25., 160.))]
    dirs = B.Array3f(np.repeat(views, m, axis=0).T.copy())
    refs = B.Float(np.repeat(cfg.ref * np.array([0.2, 1.0, 3.5, 9.0], dtype=np.float32), m))
    wf_a, wf_sa = tr.run_rays(tr.up0, tr.h0, dirs, refs, 1701, 53, loop='wavefront')
    sym_a, sym_sa = tr.run_rays(tr.up0, tr.h0, dirs, refs, 1701, 53, loop='symbolic')
    chk_a, chk_sa = tr.run_rays(tr.up0, tr.h0, dirs, refs, 1701, 53, loop='chunked:4')
    assert_paired_wavefront(tr, wf_a, wf_sa, sym_a, sym_sa)
    assert_paired_wavefront(tr, wf_a, wf_sa, chk_a, chk_sa)
    assert_lane_byte_exact(sym_a, sym_sa, chk_a, chk_sa)

    # 3) Per-path up, h, explicit floor with width-1 d and width-1 ref
    rng = np.random.default_rng(44)
    angles = rng.uniform(-0.02, 0.02, 512).astype(np.float32)
    ups = B.Array3f(np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=0))
    hs = B.Float(rng.uniform(0.05, 15.0, 512).astype(np.float32))
    floors = B.Float(rng.uniform(0.1, 5.0, 512).astype(np.float32) * float(cfg.floor))
    wf_b, wf_sb = tr.run_rays(ups, hs, tr.d0, cfg.ref, 2203, 7, floor=floors, loop='wavefront')
    sym_b, sym_sb = tr.run_rays(ups, hs, tr.d0, cfg.ref, 2203, 7, floor=floors, loop='symbolic')
    assert_paired_wavefront(tr, wf_b, wf_sb, sym_b, sym_sb)

    # 4) Invalid loop mode validation
    for bad in ('invalid', 'chunked:0', 'chunked:-2', 'chunked:abc', 'refill:0', 'refill:-1', 'refill:abc'):
        with pytest.raises(ValueError, match='E_LOOP'):
            tr.run(16, 1, loop=bad)


def test_segments_per_repeat_consistent(llvm_threads, opt, guide):
    tr = Tracer(config(opt, guide, 102.))
    for repeat in range(4):
        seed, offset = 4099 + repeat, 256 * repeat
        _, wf = tr.run(256, seed, offset, loop='wavefront')
        _, sym = tr.run(256, seed, offset, loop='symbolic')
        assert wf['segments'] == wf['events'] == sym['segments'] == sym['events']
        assert wf['segments'] >= 256


# Stratum counts and event counts (including the ground event).
_REPO_BLOCK_WIDTHS = frozenset({4, 5, 8, 9, 16, 17, 32, 33})


def test_lane_block_sum_matches_llvm(llvm_threads):
    from drjit import llvm as B
    from gmc_drjit.zones.sampling import lane_block_sum

    # The drjit extra pins 1.5.0. A different version on macOS arm64 must fail
    # here so its LLVM reduction order can be checked explicitly.
    is_mac_arm64_150 = sys.platform == 'darwin' and platform.machine() == 'arm64'
    if is_mac_arm64_150 and dr.__version__ != '1.5.0':
        pytest.fail(f'E_DRJIT_VERSION: lane_block_sum follows the Dr.Jit 1.5.0 arm64 block_sum order, found '
                    f'Dr.Jit {dr.__version__}; re-check the order (sampling.lane_block_sum) and update this guard')
    rng = np.random.default_rng(7)
    for w in range(2, 66):
        x = rng.uniform(0.1, 10.0, size=(128, w)).astype(np.float32)
        ref = np.asarray(dr.block_sum(B.Float(x.ravel()), w))
        got = np.asarray(lane_block_sum([B.Float(x[:, j]) for j in range(w)]))
        if is_mac_arm64_150 and w in _REPO_BLOCK_WIDTHS:
            assert ref.tobytes() == got.tobytes(), f'lane_block_sum byte mismatch at repo width={w}'
        else:
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=0.0)
    if is_mac_arm64_150:
        assert sampling.block_sum_order_matches(B, (*sorted(_REPO_BLOCK_WIDTHS), 12))


@pytest.mark.parametrize('nodes', [4, 8, 16, 32, 6, 12, 20, 24, 40])
def test_paired_even_nodes(llvm_threads, opt, guide, nodes):
    cfg = replace(config(opt, guide, 102.), nodes=nodes)
    tr = Tracer(cfg)
    wf_scores, wf_stats = tr.run(1024, 4099, 37, loop='wavefront')
    sym_scores, sym_stats = tr.run(1024, 4099, 37, loop='symbolic')
    assert_paired_wavefront(tr, wf_scores, wf_stats, sym_scores, sym_stats)


def test_lane_efficiency_metric(llvm_threads, opt, guide):
    from gmc_drjit.zones.estimator import _summarize_lane_segs, _warp_issued

    # Exact hand-checked useful / issued on 2 full warps of 32 + 1 tail warp of 4 lanes
    g0 = np.ones(32, dtype=np.uint32)                  # useful = 32, issued = 32 * 1 = 32
    g1 = np.array([1] * 31 + [5], dtype=np.uint32)     # useful = 36, issued = 32 * 5 = 160
    g2 = np.array([2, 2, 2, 4], dtype=np.uint32)       # useful = 10, issued = 32 * 4 = 128
    combined = np.concatenate([g0, g1, g2])
    issued = _warp_issued(combined)
    assert issued == 32 + 160 + 128 == 320
    assert np.isclose(int(combined.sum()) / issued, 78 / 320)
    assert _warp_issued(np.zeros(32, dtype=np.uint32)) == 0
    assert _warp_issued(np.array([], dtype=np.uint32)) == 0

    # GPU backends report useful / issued; LLVM reports None (packet execution)
    st_gpu = _summarize_lane_segs([combined], 'metal')
    st_llvm = _summarize_lane_segs([combined], 'llvm')
    assert np.isclose(st_gpu['lane_efficiency'], 78 / 320)
    assert st_llvm['lane_efficiency'] is None and st_llvm['segments'] == 78

    cfg = config(opt, guide, 102.)
    tr = Tracer(cfg)
    first_lane = None
    for mode in ('symbolic', 'chunked:1', 'chunked:2', 'refill:128'):
        s_on, st_on = tr.run(512, 4099, 0, loop=mode, metrics=True)
        s_off, st_off = tr.run(512, 4099, 0, loop=mode, metrics=False)
        s_def, st_def = tr.run(512, 4099, 0, loop=mode, metrics='deferred')
        assert st_on['lane_efficiency'] is None
        assert st_off['lane_efficiency'] is None and st_off['segments'] is None
        assert st_def['segments'] is None and '_finalize_metrics' in st_def
        st_fin = st_def['_finalize_metrics']()
        assert st_fin['segments'] == st_on['segments'] and st_fin['lane_efficiency'] is None
        assert s_on.tobytes() == s_off.tobytes() == s_def.tobytes()
        if first_lane is None:
            first_lane = (s_on, st_on)
        else:
            assert_lane_byte_exact(first_lane[0], first_lane[1], s_on, st_on)

    _, wf = tr.run(256, 4099, loop='wavefront')
    _, sym = tr.run(256, 4099, loop='symbolic')
    _, refill = tr.run(256, 4099, loop='refill:64')
    _, disabled = tr.run(256, 4099, loop='refill:64', metrics=False)
    assert wf.get('lane_efficiency') is sym['lane_efficiency'] is refill['lane_efficiency'] is None
    assert sym['segments'] == refill['segments'] == wf['segments']
    assert 'active_lanes' in refill and 'lane_segs_quantiles' in refill
    assert disabled['segments'] is None and 'active_lanes' not in disabled


@pytest.mark.parametrize('sza', [96., 102., 108.])
def test_refill_paired_byte_exact(llvm_threads, opt, guide, sza):
    cfg = config(opt, guide, sza)
    tr = Tracer(cfg)
    paths = 16384 if sza == 108. else 512
    wf_scores, wf_stats = tr.run(paths, 4099, 37, loop='wavefront')
    rf_scores, rf_stats = tr.run(paths, 4099, 37, loop='refill:64')
    assert_paired_wavefront(tr, wf_scores, wf_stats, rf_scores, rf_stats)
    assert rf_stats['lane_efficiency'] is None


def test_refill_per_path_inputs_small_counts_and_max_events(llvm_threads, opt, guide):
    cfg = config(opt, guide, 96.)
    tr = Tracer(cfg)
    B = tr.B

    # Per-path up, h, d, ref, floor with n_lanes < count (forces masked gather on refill)
    rng = np.random.default_rng(99)
    n = 1024
    angles = rng.uniform(-0.02, 0.02, n).astype(np.float32)
    ups = B.Array3f(np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=0))
    hs = B.Float(rng.uniform(0.05, 15.0, n).astype(np.float32))
    views = [line_of_sight(opt, 96., view_el=e, view_az=a)[2]
             for e, a in ((8., 0.), (45., 90.), (-3., 40.), (25., 160.))]
    dirs = B.Array3f(np.repeat(views, n // 4, axis=0).T.copy())
    refs = B.Float(rng.uniform(0.2, 4.0, n).astype(np.float32) * float(cfg.ref))
    floors = B.Float(rng.uniform(0.1, 3.0, n).astype(np.float32) * float(cfg.floor))
    wf_s, wf_st = tr.run_rays(ups, hs, dirs, refs, 2203, 7, floor=floors, loop='wavefront')
    rf_s, rf_st = tr.run_rays(ups, hs, dirs, refs, 2203, 7, floor=floors, loop='refill:128')
    assert_paired_wavefront(tr, wf_s, wf_st, rf_s, rf_st)

    # Small counts (1, 3) and zero count
    for cnt in (1, 3):
        ws, wst = tr.run(cnt, 17, 3, loop='wavefront')
        rs, rst = tr.run(cnt, 17, 3, loop='refill')
        assert_paired_wavefront(tr, ws, wst, rs, rst)
    z_s, z_st = tr.run(0, 17, 3, loop='refill')
    assert z_s.shape == (0, 6) and z_st['segments'] == 0 and z_st['lane_efficiency'] is None

    # max_events exceeded count matches wavefront exactly
    for limit in (1, 2):
        tr_lim = Tracer(replace(config(opt, guide, 102.), max_events=limit))
        with pytest.raises(RuntimeError, match=f'still alive after max_events={limit}') as exc_wf:
            tr_lim.run(512, 91, 5, loop='wavefront')
        with pytest.raises(RuntimeError, match=f'still alive after max_events={limit}') as exc_rf:
            tr_lim.run(512, 91, 5, loop='refill:64')
        assert str(exc_wf.value) == str(exc_rf.value)


def test_assignment_validation_and_multi_mode_check(llvm_threads, opt, guide):
    from gmc_drjit.zones.estimator import _check_assignment

    cfg = config(opt, guide, 102.)
    tr = Tracer(cfg)
    wf_s, wf_st = tr.run(1024, 4099, 13, loop='wavefront')
    first_lane = None
    for mode in ('symbolic', 'chunked:2', 'refill', 'refill:1', 'refill:7', 'refill:128'):
        ms, mst = tr.run(1024, 4099, 13, loop=mode, validate=True)
        assert_paired_wavefront(tr, wf_s, wf_st, ms, mst)
        if first_lane is None:
            first_lane = (ms, mst)
        else:
            assert_lane_byte_exact(first_lane[0], first_lane[1], ms, mst)

    # Fault injection on _check_assignment: ticket counter mismatch, missing visit, duplicate visit
    _check_assignment(np.ones(8, dtype=np.uint32), 8, ctr=np.array([12], dtype=np.uint32), n_lanes=4)
    with pytest.raises(RuntimeError, match='E_VALIDATE_TICKETS'):
        _check_assignment(np.ones(8, dtype=np.uint32), 8, ctr=np.array([11], dtype=np.uint32), n_lanes=4)
    missing = np.ones(8, dtype=np.uint32)
    missing[3] = 0
    with pytest.raises(RuntimeError, match='E_VALIDATE_VISITS.*unvisited=1'):
        _check_assignment(missing, 8, ctr=np.array([12], dtype=np.uint32), n_lanes=4)
    dup = np.ones(8, dtype=np.uint32)
    dup[5] = 2
    with pytest.raises(RuntimeError, match='E_VALIDATE_VISITS.*multi_visited=1'):
        _check_assignment(dup, 8, ctr=np.array([12], dtype=np.uint32), n_lanes=4)


def test_sunlight_lane_and_refill_variants(llvm_threads, opt, guide):
    from drjit import llvm as B
    from gmc_drjit.zones.geometry import Atmosphere

    atm = Atmosphere(B, opt)
    rng = np.random.default_rng(314)
    m = 8192
    h_np = rng.uniform(0.0, float(opt.z[-1]), m).astype(np.float32)
    h_np[:len(opt.z) - 1] = opt.z[:-1].astype(np.float32)
    mu_np = rng.uniform(-1.0, 1.0, m).astype(np.float32)
    tan_mu = -np.sqrt(np.maximum(h_np[:512] * (2 * opt.radius + h_np[:512]), 0.0)) / (opt.radius + h_np[:512])
    mu_np[:512] = (tan_mu + rng.uniform(-1e-5, 1e-5, 512)).astype(np.float32)
    mu_np[512:528] = 0.0
    up = B.Array3f(0., 0., 1.)
    hv = B.Float(h_np)
    sv = B.Array3f(np.sqrt(np.maximum(1.0 - mu_np**2, 0.0)), np.zeros_like(mu_np), mu_np)
    ref_sun = np.asarray(atm.sunlight(up, hv, sv))
    got_sun = np.asarray(atm.sunlight_lane(up, hv, sv))
    assert ref_sun.tobytes() == got_sun.tobytes()
    mask_np = rng.random(m) > 0.4
    got_masked = np.asarray(atm.sunlight_lane(up, hv, sv, active=B.Bool(mask_np)))
    assert np.where(mask_np, ref_sun, np.float32(0.0)).tobytes() == got_masked.tobytes()
    packed = Atmosphere(B, opt, packet_sun=True)
    assert np.asarray(packed.sunlight_lane(up, hv, sv)).tobytes() == ref_sun.tobytes()
    assert np.asarray(packed.sunlight_lane(up, hv, sv, active=B.Bool(mask_np))).tobytes() == got_masked.tobytes()

    # Refill with unguided + nodes=8, and guide_orders=1
    sun, x0, d0 = line_of_sight(opt, 102.)
    for cfg in (
        estimator.Config(opt, sun, x0, d0, guide=None, nodes=8, ref=0.25),
        replace(config(opt, guide, 108.), guide_orders=1),
    ):
        tr = Tracer(cfg)
        wf_s, wf_st = tr.run(1024, 517, 19, loop='wavefront')
        rf_s, rf_st = tr.run(1024, 517, 19, loop='refill:64', validate=True)
        assert_paired_wavefront(tr, wf_s, wf_st, rf_s, rf_st)
        assert rf_st['n_lanes'] == 64 and 1 <= rf_st['active_lanes'] <= 64
        assert set(rf_st['lane_segs_quantiles']) == {'p10', 'p50', 'p90', 'max'}


# Tracer turns the shell-loop shortcuts on by default. Each must stay byte-identical to the plain loops.
PLAIN = {'skip_empty_prefix': False, 'stream_masses': False, 'packet_cursor': False, 'packet_sun': False}


def test_shell_shortcuts_byte_exact(llvm_threads, opt, guide):
    for sza in (96., 102.):
        cfg = config(opt, guide, sza)
        args = (2048, 4099, 37)
        baseline = Tracer(cfg, **PLAIN).run(*args)
        assert np.count_nonzero(baseline[0][:, 0]) > 30
        for name in PLAIN:
            assert_lane_byte_exact(*baseline, *Tracer(cfg, **{**PLAIN, name: True}).run(*args))
        every = Tracer(cfg)
        for mode in ('symbolic', 'chunked:2', 'refill:31'):
            assert_lane_byte_exact(*baseline, *every.run(*args, loop=mode, validate=True))


def test_no_skip_zero_shells_byte_exact(llvm_threads, opt, guide):
    cfg = config(opt, guide, 102.)
    tr = Tracer(cfg)
    wf_s, wf_st = tr.run(1024, 4099, 13, loop='wavefront')
    first_lane = None
    for mode in ('symbolic', 'chunked:2', 'refill:64'):
        s_off, st_off = tr.run(1024, 4099, 13, loop=mode, skip_zero_shells=False)
        assert_paired_wavefront(tr, wf_s, wf_st, s_off, st_off)
        if first_lane is None:
            first_lane = (s_off, st_off)
        else:
            assert_lane_byte_exact(first_lane[0], first_lane[1], s_off, st_off)
        s_val, st_val = tr.run(1024, 4099, 13, loop=mode, validate=True, skip_zero_shells=False)
        assert_lane_byte_exact(s_off, st_off, s_val, st_val)


@pytest.mark.parametrize('mode', ['refill:32', 'chunked:2', 'symbolic'])
def test_kernel_assignment_mutations(llvm_threads, opt, guide, mode):
    cfg = config(opt, guide, 96.)
    tr = Tracer(cfg)
    clean_s, _ = tr.run(256, 4099, 13, loop=mode, validate=False)

    try:
        # 1) Skip one path -> caught by E_VALIDATE_VISITS (unvisited=1)
        tr._test_fault = ('skip', 5)
        with pytest.raises(RuntimeError, match='E_VALIDATE_VISITS.*unvisited=1'):
            tr.run(256, 4099, 13, loop=mode, validate=True)

        # 2) Run/write one path twice -> caught by E_VALIDATE_VISITS (multi_visited=1)
        tr._test_fault = ('duplicate', 5)
        with pytest.raises(RuntimeError, match='E_VALIDATE_VISITS.*multi_visited=1'):
            tr.run(256, 4099, 13, loop=mode, validate=True)

        # 2b) Refill extra ticket executing path 5 twice without skipping any path -> E_VALIDATE_TICKETS
        if mode.startswith('refill'):
            tr._test_fault = ('duplicate_ticket', 5)
            with pytest.raises(RuntimeError, match='E_VALIDATE_TICKETS'):
                tr.run(256, 4099, 13, loop=mode, validate=True)

        # 3) Swap write slots 2 <-> 7: visits == 1 everywhere, tickets match, but scores corrupted -> E_VALIDATE_PATH_ID
        tr._test_fault = ('swap', 2, 7)
        swapped_s, _ = tr.run(256, 4099, 13, loop=mode, validate=False)
        assert not np.array_equal(swapped_s, clean_s)
        if not mode.startswith('chunked'):
            assert np.array_equal(swapped_s[2], clean_s[7]) and np.array_equal(swapped_s[7], clean_s[2])
        with pytest.raises(RuntimeError, match='E_VALIDATE_PATH_ID.*2 slots'):
            tr.run(256, 4099, 13, loop=mode, validate=True)
    finally:
        tr._test_fault = None


def test_reordered_probe_false_branch(llvm_threads, opt, guide, monkeypatch):
    cfg = replace(config(opt, guide, 96.), nodes=16)
    tr = Tracer(cfg)
    wf_s, wf_st = tr.run(1024, 4099, 37, loop='wavefront')
    sym_s, sym_st = tr.run(1024, 4099, 37, loop='symbolic')
    rf_s, rf_st = tr.run(1024, 4099, 37, loop='refill:64')

    probed = []

    def fake_probe(B, widths):
        probed.append(tuple(widths))
        return False

    monkeypatch.setattr(sampling, 'block_sum_order_matches', fake_probe)
    assert assert_paired_wavefront(tr, wf_s, wf_st, sym_s, sym_st) == 'rtol'
    assert assert_paired_wavefront(tr, wf_s, wf_st, rf_s, rf_st) == 'rtol'
    assert probed == [(16, 17, 12), (16, 17, 12)]
    assert_lane_byte_exact(sym_s, sym_st, rf_s, rf_st)

    i0 = int(np.argmax(wf_s[:, 0]))
    assert wf_s[i0, 0] > 0
    perturbed_ok = sym_s.copy()
    perturbed_ok[i0, 0] = np.float32(perturbed_ok[i0, 0] * (1.0 + 5e-4))
    assert assert_paired_wavefront(tr, wf_s, wf_st, perturbed_ok, sym_st) == 'rtol'
    perturbed_bad = sym_s.copy()
    perturbed_bad[i0, 0] = np.float32(perturbed_bad[i0, 0] * (1.0 + 2e-3))
    with pytest.raises(AssertionError, match='max per-path relative diff'):
        assert_paired_wavefront(tr, wf_s, wf_st, perturbed_bad, sym_st)


def test_default_loop_is_megakernel(llvm_threads, opt, guide):
    """The implicit loop agrees with explicit refill for scalar and broadcast inputs."""
    assert DEFAULT_LOOP == 'refill:65536'
    cfg = config(opt, guide, 102.)
    tr = Tracer(cfg)
    n = 65536 + 257  # exhaust the default lane pool and request another ticket
    d_s, d_st = tr.run(n, 4099, 37)
    e_s, e_st = tr.run(n, 4099, 37, loop=DEFAULT_LOOP)
    assert_lane_byte_exact(d_s, d_st, e_s, e_st)
    r_s, r_st = tr.run_rays(tr.up0, tr.h0, tr.d0, cfg.ref, 4099, 37, floor=cfg.floor, count=n)
    assert_lane_byte_exact(d_s, d_st, r_s, r_st)
    wf_s, wf_st = tr.run(n, 4099, 37, loop='wavefront')
    assert_paired_wavefront(tr, wf_s, wf_st, d_s, d_st)
