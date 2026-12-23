"""Backward Monte Carlo for intensity or Stokes radiance at one observer and view direction, unit solar irradiance.

A path state is (x, d, a, na, ng): position, look direction, weighted adjoint rows for the requested analysers,
and the numbers of atmospheric scatterings and ground reflections behind it. On every segment (x along d to the ground
or the top):

1. Direct score. Light that comes from the sun and is scattered once more on this segment, or reflected by the ground at
   its end. mode 'segment': stratified jittered nodes over the whole segment. mode 'point': the classical local estimate
   at the next vertex (step 2). A scattering score goes to order (na + 1, ng), a ground score to (na, ng + 1).
2. Continuation. One event from a single measure: a density over the segment plus an atom at the ground end. The event
   probability mixes the analogue law (collision forced when the segment ends at the top) with guide masses; the vertex
   inside a chosen stratum follows the analogue conditional density. The weight is the physical kernel over the
   probability actually used.
3. Direction. A mixture of the phase function and guide cells, evaluated for whichever branch produced the sample.
4. Roulette with survival probability r in [r_min, 1]; survivors are divided by r.

A path reflected by the ground continues from the reflection point itself (Shells.trace handles a start on the surface).
Paths end by roulette only; run() raises if any is still alive after max_events events.

The guide enters only the probabilities of steps 2 to 4.
"""
from dataclasses import dataclass, replace

import numpy as np

from gmc.optics import validate_coefficients
from gmc.sampling import collision_depth, collision_masses, validate_sampling

from . import phase
from .geometry import Shells
from .guide import strata, sun_transmittance

ORDERS = ('total', 'a1', 'a2', 'a3p', 'g12', 'g3p')  # a*: no ground reflection, by atmospheric scatterings; g*: with one


@dataclass
class Config:
    opt: object
    sun: np.ndarray  # unit vector towards the sun
    x0: np.ndarray
    d0: np.ndarray
    mode: str = 'segment'  # 'segment' or 'point'
    guide: object = None
    nodes: int = 16
    alpha_s: float = 0.3  # analogue share of the distance mixture
    alpha_d: float = 0.3  # phase-function share of the direction mixture
    ref: float = 1.0  # roulette scale: importance = a_I (L_guide + floor) / ref, or a_I / ref without a guide
    floor: float = 0.0
    r_min: float = 0.05
    max_events: int = 400
    guide_orders: int = None  # guide events and directions only below this many scatterings (None: always); roulette always
    shells: object = None
    stokes: bool = False
    reference_rotation_deg: float = 0.0
    components: int = 3
    aerosol_direct: bool = False
    geometry: object = None  # a surface.Saddle or surface.Ridge world; None is the sphere of opt.radius
    alpha_g: float = None  # cosine share of the ground reflections (GPU ridge tracer only); None samples the cosine law

    def __post_init__(self):
        self.validate()

    def validate(self):
        validate_sampling(self)
        if self.geometry is not None:
            if not np.array_equal(self.geometry.z, self.opt.z):
                raise ValueError('E_GEOMETRY: the world and the optics use different levels')
            unsupported = [name for name, on in (
                ('stokes', self.stokes), ('components=4', self.components == 4), ('mode=point', self.mode == 'point'),
                ('aerosol_direct', self.aerosol_direct), ('shells', self.shells is not None)) if on]
            if unsupported:
                raise ValueError('E_GEOMETRY: not implemented for this world: ' + ', '.join(unsupported))
        if not isinstance(self.components, (int, np.integer)) or self.components not in (3, 4):
            raise ValueError('E_COMPONENTS: expected 3 or 4')
        matrix = getattr(self.opt, 'aer_matrix', None)
        coupled = matrix is not None and any(np.any(np.asarray(matrix)[k, 4]) and np.any(self.opt.sca[:, k + 1] > 0)
                                             for k in range(len(matrix)))
        if self.components == 3 and coupled:
            raise ValueError('E_COMPONENTS: aerosol P34 couples circular polarisation into I, Q and U; use components=4')


def event_masses(cfg, ray, edges, tau_edges, t, k, tau, x, d, off=None):
    """Probabilities of the continuation events: one per stratum (m, n) and one for the ground end (m,).
    off: paths that use the analogue law alone (guide_orders reached)."""
    opt = cfg.opt
    analog, t_end = collision_masses(tau_edges)
    ground = np.where(ray.ground, t_end, 0.0)
    norm = analog.sum(1) + ground
    norm = np.where(norm > 0, norm, 1.0)  # nothing to hit: all probabilities stay zero and the path ends
    analogue_scatter, analogue_ground = analog / norm[:, None], ground / norm
    if cfg.guide is None:
        return analog, analogue_scatter, analogue_ground
    layer = ray.layer_of(k)
    pos = x[:, None, :] + (t - ray.t0[:, None])[..., None] * d[:, None, :]
    src, _ = cfg.guide.source(pos, np.broadcast_to(d[:, None, :], pos.shape), cfg.sun)
    guide_mass = np.diff(edges, axis=1) * np.append(opt.sca_total, 0.)[layer] * np.exp(-tau) * src
    end = x + ray.length[:, None] * d
    _, mean = cfg.guide.source(end, d, cfg.sun)
    guide_ground_mass = np.where(ray.ground, t_end * opt.albedo * mean, 0.0)
    guide_total = guide_mass.sum(1) + guide_ground_mass
    use_guide = guide_total > 0
    if off is not None:
        use_guide = use_guide & ~off
    guide_share = np.where(use_guide, 1 - cfg.alpha_s, 0.0)
    guide_total = np.where(use_guide, guide_total, 1.0)
    analogue_share = 1 - guide_share
    scatter = analogue_share[:, None] * analogue_scatter + guide_share[:, None] * guide_mass / guide_total[:, None]
    ground = analogue_share * analogue_ground + guide_share * guide_ground_mass / guide_total
    return analog, scatter, ground


def direction(cfg, x, d_old, frac, rng, off=None):
    """New look directions at scattering points x and the density per steradian actually used for them.
    off: paths that sample the phase function alone (guide_orders reached)."""
    opt, m = cfg.opt, len(x)
    if cfg.guide is None:
        return phase.sample(opt, frac, d_old, rng)
    g = cfg.guide
    dirs, rad = g.cells(x, cfg.sun)
    mu = np.clip(np.einsum('mear,mr->mea', dirs, d_old), -1, 1)
    # Also cover guides supplied in memory without an NPZ load.
    with np.errstate(over='raise', invalid='raise'):
        mass = (phase.p11(opt, frac[:, None, None, :], mu) * rad * g.omega[None]).reshape(m, -1)
        tot = mass.sum(1)
    ok = tot > 0
    if off is not None:
        ok = ok & ~off
    prob = np.where(ok[:, None], mass / np.where(ok, tot, 1.0)[:, None], 0.0)
    use_cell = ok & (rng.random(m) >= cfg.alpha_d)
    d_new, _ = phase.sample(opt, frac, d_old, rng)
    if use_cell.any():
        cdf = np.cumsum(prob[use_cell], axis=1)
        pick = np.minimum((cdf < (rng.random(use_cell.sum()) * cdf[:, -1])[:, None]).sum(1), prob.shape[1] - 1)
        n_az = g.omega.shape[1]
        d_new[use_cell] = g.sample_in_cell(x[use_cell], cfg.sun, pick // n_az, pick % n_az, rng)
    ie, ia = g.cell_of(x, d_new, cfg.sun)
    cell_pdf = prob.reshape(m, g.ne, -1)[np.arange(m), ie, ia] / g.omega[ie, ia]
    ph_pdf = phase.sampling_pdf(opt, frac, np.clip(np.einsum('ij,ij->i', d_new, d_old), -1, 1))
    share = np.where(ok, cfg.alpha_d, 1.0)
    return d_new, share * ph_pdf + (1 - share) * cell_pdf


@dataclass
class Paths:
    """Live paths: row in the score table, position, look direction, adjoint Stokes row, scatterings, reflections."""
    idx: np.ndarray
    x: np.ndarray
    d: np.ndarray
    a: np.ndarray
    na: np.ndarray
    ng: np.ndarray


def start(cfg, m):
    if cfg.stokes:
        rows = phase.observer_rows(cfg.x0, cfg.d0, cfg.sun, cfg.reference_rotation_deg, cfg.components)
        a = np.broadcast_to(rows, (m, *rows.shape)).copy()
    else:
        a = np.zeros((m, cfg.components))
        a[:, 0] = 1.0
    return Paths(np.arange(m), np.broadcast_to(cfg.x0, (m, 3)).astype(float), np.broadcast_to(cfg.d0, (m, 3)).astype(float), a,
                 np.zeros(m, int), np.zeros(m, int))


def _add(score, rows, value, n_atm, n_ground):
    score[rows, 0] += value
    col = np.where(n_ground > 0, np.where(n_atm >= 3, 5, 4), np.minimum(n_atm, 3))
    np.add.at(score, (rows, col), value)


def _solar_score(adjoint, opt, frac, incoming, outgoing, factor):
    scattered = phase.row_times_mueller(adjoint, opt, frac, incoming, outgoing)
    return factor * scattered[..., 0] / phase.FOUR_PI


def _sum_nodes(path_count, rows, values):
    total = np.zeros((path_count, len(values)))
    np.add.at(total, rows, values.T)
    return total


def advance(cfg, paths, rng, score, stats):
    """One segment for every live path: direct scores into score, then one continuation event. Returns the survivors."""
    opt, sun = cfg.opt, cfg.sun
    if cfg.geometry is None and cfg.shells is None:
        # Keep the caller's settings as they are: shells stored there would outlive a change of optics.
        cfg = replace(cfg, shells=Shells(opt.z, opt.radius))
    sh = cfg.shells if cfg.geometry is None else cfg.geometry
    # Row n is the vacuum that a ray can cross in a bounded world.
    sca = np.append(opt.sca_total, 0.)
    ext = np.append(opt.ext, 0.)
    frac_layer = np.vstack((opt.sca, np.zeros(3))) / np.maximum(sca, 1e-300)[:, None]
    single_scattering_albedo = np.divide(sca, ext, out=np.zeros_like(sca), where=ext > 0)
    idx, x, d, na, ng = paths.idx, paths.x, paths.d, paths.na, paths.ng
    # Broadcast each path's scattering geometry over its analyser rows.
    a = paths.a.swapaxes(0, 1) if cfg.stokes else paths.a[None]
    if cfg.aerosol_direct:
        if 'aerosol_direct' not in stats:
            stats['aerosol_direct'] = np.zeros_like(score[:, 0])
        aerosol_score = stats['aerosol_direct'] if cfg.stokes else stats['aerosol_direct'][:, None]
    if not cfg.stokes:
        score = score[..., None]
    n = len(idx)
    stats['segments'] += n
    ray = sh.trace(x, d)
    cum_e, c_e = ray.cumulative(opt.ext)
    cum_s, c_s = ray.cumulative(opt.sca_total)
    edges = strata(ray, cum_s, c_s, cfg.nodes)
    tau_edges, _ = ray.partial(cum_e, c_e, edges)
    tau_edges[:, -1] = cum_e[:, -1]
    t = edges[:, :-1] + rng.random((n, cfg.nodes)) * np.diff(edges, axis=1)
    tau, k = ray.partial(cum_e, c_e, t)
    end = x + ray.length[:, None] * d
    t_end = np.exp(-cum_e[:, -1])
    # ground direct score, the same in both modes
    mu0 = sh.ground_cosine(end, sun)
    gsel = ray.ground & (mu0 > 0)
    if gsel.any():
        tg = sun_transmittance(sh, opt.ext, end, sun, gsel)
        ground = a[..., 0] * t_end * opt.albedo * mu0 * tg / np.pi
        _add(score, idx[gsel], ground.T[gsel], na[gsel], ng[gsel] + 1)
    if cfg.mode == 'segment':
        layer = ray.layer_of(k)
        pos = x[:, None, :] + (t - ray.t0[:, None])[..., None] * d[:, None, :]
        visible = sh.lit(pos, sun)
        if cfg.geometry is not None:
            visible &= sca[layer] > 0
        ts = sun_transmittance(sh, opt.ext, pos, sun, visible)
        has = ts.any(1)
        if has.any():
            r, c = np.nonzero(ts[has] > 0)
            rows = np.nonzero(has)[0][r]
            frac = frac_layer[layer[rows, c]]
            adjoint, incoming, outgoing = a[:, rows], np.broadcast_to(-sun, (len(rows), 3)), -d[rows]
            factor = np.diff(edges, axis=1)[rows, c] * sca[layer[rows, c]] * np.exp(-tau[rows, c]) * ts[rows, c]
            val = _solar_score(adjoint, opt, frac, incoming, outgoing, factor)
            tot = _sum_nodes(n, rows, val)
            _add(score, idx[has], tot[has], na[has] + 1, ng[has])
            if cfg.aerosol_direct:
                dust = _solar_score(adjoint, opt, frac * [0., 1., 1.], incoming, outgoing, factor)
                aerosol_score[idx[has]] += _sum_nodes(n, rows, dust)[has]
    # continuation event
    off = None if cfg.guide is None or cfg.guide_orders is None else na >= cfg.guide_orders
    analog, ps, pg = event_masses(cfg, ray, edges, tau_edges, t, k, tau, x, d, off=off)
    possible = ps.sum(1) + pg > 0
    u = rng.random(n)
    cdf = np.cumsum(ps, axis=1)
    to_ground = u >= cdf[:, -1]
    to_ground &= pg > 0
    j = np.minimum((cdf < u[:, None]).sum(1), cfg.nodes - 1)
    # the last stratum with positive probability absorbs round-off when the ground atom is empty
    bad = ~to_ground & (ps[np.arange(n), j] <= 0)
    if bad.any():
        j[bad] = (ps[bad] > 0).cumsum(1).argmax(1)
    rows = np.arange(n)
    target = collision_depth(tau_edges[rows, j], tau_edges[rows, j + 1], analog[rows, j], rng.random(n))
    tv, kv = ray.invert(cum_e, c_e, target[:, None])
    vertex_layer = ray.layer_of(kv[:, 0])
    with np.errstate(divide='ignore', invalid='ignore'):
        scatter_weight = np.where(ps[rows, j] > 0, single_scattering_albedo[vertex_layer] * analog[rows, j] / ps[rows, j], 0.0)
        ground_weight = np.where(pg > 0, t_end * opt.albedo / pg, 0.0)
    x_new = np.where(to_ground[:, None], end, x + (tv[:, 0] - ray.t0)[:, None] * d)
    frac = frac_layer[vertex_layer]
    if cfg.mode == 'point':
        pv = ~to_ground
        if pv.any():
            ts = sun_transmittance(sh, opt.ext, x_new, sun, pv & sh.lit(x_new, sun))
            incoming = np.broadcast_to(-sun, (n, 3))
            factor = scatter_weight * ts
            val = _solar_score(a, opt, frac, incoming, -d, factor)
            _add(score, idx[pv], val.T[pv], na[pv] + 1, ng[pv])
            if cfg.aerosol_direct:
                dust = _solar_score(a, opt, frac * [0., 1., 1.], incoming, -d, factor)
                aerosol_score[idx[pv]] += dust.T[pv]
    # direction and the weight of the event
    d_new = np.empty_like(d)
    a_new = np.empty_like(a)
    g = to_ground
    if g.any():
        normal = sh.ground_normal(end[g])
        d_new[g] = phase.rotate_about(normal, np.sqrt(rng.random(g.sum())), rng.random(g.sum()) * 2 * np.pi)
        a_new[:, g] = 0.0
        a_new[:, g, 0] = a[:, g, 0] * ground_weight[g]
    v = ~g
    if cfg.geometry is not None:  # a ray through vacuum alone has no vertex
        v &= possible
        d_new[~possible], a_new[:, ~possible] = d[~possible], 0.
    if v.any():
        dn, q = direction(cfg, x_new[v], d[v], frac[v], rng, off=None if off is None else off[v])
        d_new[v] = dn
        weight = scatter_weight[v]
        scale = np.divide(weight, phase.FOUR_PI * q, out=np.zeros_like(weight), where=weight != 0)
        a_new[:, v] = phase.row_times_mueller(a[:, v], opt, frac[v], -dn, -d[v]) * scale[:, None]
    na = na + v
    ng = ng + g
    stats['events'] += n
    # roulette
    if cfg.guide is None:
        imp = a_new[0, :, 0] / cfg.ref
    else:
        imp = a_new[0, :, 0] * (cfg.guide.radiance(x_new, d_new, sun) + cfg.floor) / cfg.ref
    r = np.clip(imp, cfg.r_min, 1.0)
    keep = (rng.random(n) < r) & (a_new[0, :, 0] > 0) & possible
    a_new /= r[:, None]
    a_next = a_new.swapaxes(0, 1) if cfg.stokes else a_new[0]
    return Paths(idx[keep], x_new[keep], d_new[keep], a_next[keep], na[keep], ng[keep])


def run(cfg, m, rng):
    """Return per-path scores by order and counters. Stokes output adds an I,Q,U[,V] axis.

    aerosol_direct records the aerosol part of the direct atmospheric score for each path.
    """
    cfg.validate()
    if cfg.alpha_g is not None:
        raise ValueError('E_ALPHA_G: guided ground reflections need the GPU ridge tracer')
    validate_coefficients(cfg.opt)
    shape = (m, len(ORDERS))
    score = np.zeros((*shape, cfg.components) if cfg.stokes else shape)
    stats = {'events': 0, 'segments': 0}
    if cfg.aerosol_direct:
        stats['aerosol_direct'] = np.zeros_like(score[:, 0])
    paths = start(cfg, m)
    for _ in range(cfg.max_events):
        if not len(paths.idx):
            break
        paths = advance(cfg, paths, rng, score, stats)
    if len(paths.idx):  # their later scores would be missing from every order column
        raise RuntimeError(f'{len(paths.idx)} of {m} paths are still alive after max_events={cfg.max_events}')
    return score, stats
