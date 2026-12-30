#!/usr/bin/env python3
"""Audit scene sampling, retinal units and texture sensitivity without retraining."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mstd-movie-v1-mt-mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr

import run_image_sequence_v1_mt as base
import simoncelli_heeger_movie_frontend as sh
from image_sequence_v1_mt_coverage import FullStimulusCoverageMT

SOURCE = base.OUT_BASE / "coverage90_control"
OUT = base.OUT_BASE / "sampling_and_frontend_diagnostics"
NATIVE = np.array([i for i, (a, e) in enumerate(base.plotting.STIM)
                   if (abs(e) == 90 and a == 0) or (abs(e) != 90 and a % 45 == 0)])
STIM = base.plotting.STIM[NATIVE]
RING = np.flatnonzero(STIM[:, 1] == 0)


def render_times(azimuth, elevation, seed, times, config, speed=4.):
    """Same signed-dot projection/splatting as the saved renderer, at explicit times."""
    points, signs = sh.world_points(config, seed)
    movie = np.empty((config.size, config.size, len(times)))
    for frame, t in enumerate(times):
        xy, visible = sh.project_points(points, t, azimuth, elevation, speed, (0, 0, 0), config)
        visible &= (xy[:, 0] > -1) & (xy[:, 0] < config.size) & (xy[:, 1] > -1) & (xy[:, 1] < config.size)
        pos, values = xy[visible], signs[visible]
        floor = np.floor(pos).astype(int)
        fraction = pos-floor
        image = np.zeros((config.size, config.size))
        for dx, dy in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            xx, yy = floor[:, 0]+dx, floor[:, 1]+dy
            weight = (fraction[:, 0] if dx else 1-fraction[:, 0]) * (fraction[:, 1] if dy else 1-fraction[:, 1])
            keep = (xx >= 0) & (xx < config.size) & (yy >= 0) & (yy < config.size)
            np.add.at(image, (yy[keep], xx[keep]), values[keep]*weight[keep])
        image = gaussian_filter(image, config.dot_sigma_px, mode="constant")*2*np.pi*config.dot_sigma_px**2
        movie[:, :, frame] = np.clip(.5+.35*image, 0, 1)
    return movie


def audit_training_sampling():
    rows, coverage = [], []
    for condition, _, _ in base.plotting.SPECS:
        table = pd.read_csv(SOURCE / condition / "training_stimuli.csv")
        rows.append(dict(population=condition, n_movies=len(table), n_unique_scenes=table.texture_seed.nunique(),
                         min_speed=table.speed.min(), max_speed=table.speed.max(),
                         azimuth_angle_uniform=condition == "Uniform-L2", elevation_angle_uniform=condition == "Uniform-L2"))
        for azimuth in np.arange(0, 360, 45):
            difference = np.abs((table.azimuth_deg-azimuth+180) % 360-180)
            coverage.append(dict(population=condition, azimuth_deg=azimuth,
                                  n_movies_azimuth_sector_and_el_within_15=int(((difference < 22.5) &
                                                                            (np.abs(table.elevation_deg) <= 15)).sum())))
    pd.DataFrame(rows).to_csv(OUT / "training_scene_sampling.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "horizontal_training_coverage.csv", index=False)
    return rows


def stimulus_statistics(config, n_scenes=64):
    rows, speeds = [], []
    for seed in range(90000, 90000+n_scenes):
        points, _ = sh.world_points(config, seed)
        for azimuth in np.arange(0, 360, 45):
            movie = sh.self_motion_movie(azimuth, 0, seed=seed, config=config)
            for frame in [0, config.frames//2, config.frames-1]:
                t = frame/config.fps
                xy, good = sh.project_points(points, t, azimuth, 0, 4, (0, 0, 0), config)
                xy1, good1 = sh.project_points(points, t+1/config.fps, azimuth, 0, 4, (0, 0, 0), config)
                mask = good & good1 & np.all((xy >= 0) & (xy <= config.size-1), axis=1)
                displacement = np.linalg.norm(xy1[mask]-xy[mask], axis=1)
                rows.append(dict(seed=seed, azimuth_deg=azimuth, frame=frame, time_s=t,
                    n_visible=int(mask.sum()), rms_contrast=float(movie[:, :, frame].std()),
                    mean_luminance=float(movie[:, :, frame].mean()),
                    clipped_fraction=float(np.mean((movie[:, :, frame] == 0) | (movie[:, :, frame] == 1))),
                    median_displacement_px_frame=float(np.median(displacement)),
                    displacement_p95=float(np.quantile(displacement, .95))))
                if frame == config.frames//2:
                    speeds.extend(dict(seed=seed, azimuth_deg=azimuth, speed_px_frame=float(s)) for s in displacement)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "movie_density_contrast_and_speeds.csv", index=False)
    speed_table = pd.DataFrame(speeds)
    speed_table.to_csv(OUT / "visible_dot_displacements.csv", index=False)
    return table, speed_table


def training_speed_check(config):
    rows, summaries = [], {}
    for condition, _, _ in base.plotting.SPECS:
        table = pd.read_csv(SOURCE / condition / "training_stimuli.csv")
        speeds = []
        for index in np.linspace(0, len(table)-1, 64).astype(int):
            row = table.iloc[index]
            points, _ = sh.world_points(config, int(row.texture_seed))
            rotation = [row.rotation_x, row.rotation_y, row.rotation_z]
            t = (config.frames//2)/config.fps
            xy, good = sh.project_points(points, t, row.azimuth_deg, row.elevation_deg, row.speed, rotation, config)
            xy1, good1 = sh.project_points(points, t+1/config.fps, row.azimuth_deg, row.elevation_deg, row.speed, rotation, config)
            mask = good & good1 & np.all((xy >= 0) & (xy <= config.size-1), axis=1)
            value = np.linalg.norm(xy1[mask]-xy[mask], axis=1)
            speeds.append(value)
            rows.append(dict(population=condition, movie_index=int(index), visible_dots=int(len(value)),
                             median_displacement_px_frame=float(np.median(value)),
                             p95_displacement_px_frame=float(np.quantile(value, .95))))
        values = np.concatenate(speeds)
        summaries[condition] = dict(n_sampled_movies=64, n_visible_dots=len(values),
            displacement_percentiles_px_frame=np.quantile(values, [.05, .5, .95]).tolist(),
            fraction_below_1_px_frame=float(np.mean(values < 1)))
    pd.DataFrame(rows).to_csv(OUT / "actual_training_movie_motion_speeds.csv", index=False)
    (OUT / "actual_training_movie_motion_speeds.json").write_text(json.dumps(summaries, indent=2)+"\n")
    return summaries


def frontend_protocol(model):
    directions = np.arange(0, 360, 15)
    speeds = [.125, .25, .5, 1, 2, 4, 6]
    responses = np.array([[model.original.center(model.original.transform(sh.drifting_grating(
        (37, 37, 39), direction=np.deg2rad(a), speed=s))).mean(axis=0)
        for a in directions] for s in speeds])
    np.savez_compressed(OUT / "frontend_grating_protocol.npz", directions_deg=directions,
                         speeds_px_frame=speeds, response=responses, mt_velocities=model.original.mt_velocities,
                         v1_directions=model.original.v1_directions)
    rows = []
    for speed, value in zip(speeds, responses):
        gain = value.sum(axis=1)
        rows.append(dict(speed_px_frame=speed, population_direction_cv=float(gain.std()/gain.mean()),
                         max_min_population_gain=float(gain.max()/gain.min())))
    pd.DataFrame(rows).to_csv(OUT / "frontend_direction_gain.csv", index=False)
    return np.array(speeds), directions, responses


def retinal_support_audit(model):
    rows = []
    radius = model.padding
    for y in model.positions:
        for x in model.positions:
            active_width = min(50, x+radius)-max(0, x-radius)+1
            active_height = min(50, y+radius)-max(0, y-radius)+1
            rows.append(dict(x_pixel=int(x), y_pixel=int(y),
                support_intersects_surround=bool(active_width < 2*radius+1 or active_height < 2*radius+1),
                active_bounding_support_fraction=active_width*active_height/(2*radius+1)**2))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "retinal_filter_support.csv", index=False)
    return dict(bounding_support_width_pixels=2*radius+1,
        fraction_centers_intersecting_surround=float(frame.support_intersects_surround.mean()),
        mean_active_bounding_support_fraction=float(frame.active_bounding_support_fraction.mean()),
        note="Bounding support fractions are not Gaussian-weighted effective RF mass.")


def channel_calibration_and_energy(model):
    rows = []
    for i, (angle, speed) in enumerate(model.original.mt_velocities):
        grating = sh.drifting_grating((37, 37, 39), direction=angle, speed=speed)
        full = model.original.center(model.original.transform(grating)).mean(axis=0)
        reference = model.original.center(model.original.transform((grating+1)/2)).mean(axis=0)
        rows.append(dict(channel=i, direction_deg=np.rad2deg(angle), nominal_speed_px_frame=speed,
                         own_grating_response_full_range=full[i], own_grating_response_reference_range=reference[i],
                         winning_channel_full_range=int(np.argmax(full))))
    pd.DataFrame(rows).to_csv(OUT / "per_channel_grating_calibration.csv", index=False)
    with np.load(SOURCE / "evaluation_mt.npz") as z:
        features = z["per_texture_X"].reshape(32, 5, 24, 225, 19)
        channel_power = np.mean(np.sum(features**2, axis=3), axis=(0, 1, 2))
        ring = z["X"].reshape(5, 24, 225, 19)[2]
    centered_power = np.sum((ring-ring.mean(axis=0))**2, axis=(0, 1))
    centered_power /= centered_power.sum()
    pd.DataFrame(dict(channel=np.arange(19), squared_vector_fraction=channel_power)).to_csv(
        OUT / "mt_channel_energy_allocation.csv", index=False)
    pd.DataFrame(dict(channel=np.arange(19), centered_ring_signal_fraction=centered_power)).to_csv(
        OUT / "mt_channel_centered_signal_allocation.csv", index=False)
    return dict(static_squared_vector_fraction=float(channel_power[0]),
                 slow_squared_vector_fraction=float(channel_power[1:7].sum()),
                 fast_squared_vector_fraction=float(channel_power[7:].sum()),
                 static_centered_ring_signal_fraction=float(centered_power[0]),
                 slow_centered_ring_signal_fraction=float(centered_power[1:7].sum()),
                 fast_centered_ring_signal_fraction=float(centered_power[7:].sum()),
                 note="Average over 32 scenes and the saved 120-heading evaluation grid; includes baseline activity.")


def evaluate_variant(model, config, mode, n_scenes):
    path = OUT / f"{mode}_features.npy"
    progress = OUT / f"{mode}_progress.json"
    features = (np.load(path, mmap_mode="r+") if path.exists() else
                np.lib.format.open_memmap(path, mode="w+", dtype=float, shape=(n_scenes, len(STIM), 4275)))
    assert features.shape == (n_scenes, len(STIM), 4275)
    completed = json.loads(progress.read_text())["n_scenes"] if progress.exists() else 0
    if mode == "original" and completed == 0:
        with np.load(SOURCE / "evaluation_mt.npz") as old:
            features[:32] = old["per_texture_X"][:, NATIVE]
        completed = 32
    times = (np.arange(config.frames)-(config.frames-1)/2)/config.fps
    for repeat in range(completed, n_scenes):
        for index, (azimuth, elevation) in enumerate(STIM):
            if mode == "centered":
                movie = render_times(azimuth, elevation, 90000+repeat, times, config)
            else:
                movie = sh.self_motion_movie(azimuth, elevation, speed=1 if mode == "slow" else 4,
                                              seed=90000+repeat, config=config)
            features[repeat, index] = sh.mt_feature_vector(model, movie)
        features.flush()
        progress.write_text(json.dumps(dict(n_scenes=repeat+1))+"\n")
        if (repeat+1) % 8 == 0:
            print(f"{mode}: {repeat+1}/{n_scenes} independent evaluation scenes", flush=True)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(np.linalg.norm(features, axis=2), 1, atol=1e-10)
    return features


def project_fixed_readouts(features, condition, mode):
    weights = np.vstack([np.load(SOURCE / condition / f"nmf_run_{i:02d}.npz")["W"] for i in range(1, 15)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        response = np.matmul(features.reshape(-1, 4275), weights.T).reshape(len(features), len(STIM), -1)
    reference = sh.mix_channels(features[[0, -1]], weights)
    np.testing.assert_allclose(response[[0, -1]], reference, rtol=1e-12, atol=1e-12)
    assert np.isfinite(response).all() and np.min(response) >= 0
    (OUT / f"{mode}_{condition}_projection_audit.json").write_text(json.dumps(dict(
        warnings=list(dict.fromkeys(str(w.message) for w in caught)),
        validated_against_direct_sums=True, finite_nonnegative=True))+"\n")
    np.save(OUT / f"{mode}_{condition}_responses.npy", response)
    return response


def pd_azimuth(response):
    return base.plotting.preferred_directions_poledup(STIM, response, baseline_subtract="none")[0]


def preferred_definition_check(responses):
    angles = STIM[RING, 0]
    directions = np.column_stack([np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))])
    summaries, units = [], []
    for condition, response in responses.items():
        mean = response.mean(axis=0)
        ring = mean[RING]
        vector = np.einsum("si,sn->in", directions, ring, optimize=False)
        resultant = np.linalg.norm(vector, axis=0)/ring.sum(axis=0)
        preferred = pd_azimuth(mean)
        peak = angles[np.argmax(ring, axis=0)]
        ring_preferred = np.rad2deg(np.arctan2(vector[1], vector[0])) % 360
        scaled = (ring-ring.min(axis=0))/(np.ptp(ring, axis=0)+1e-15)
        two_lobed = ((scaled[0] > .75) & (scaled[4] > .75)) | ((scaled[2] > .75) & (scaled[6] > .75))
        difference = np.abs((preferred-peak+180) % 360-180)
        summaries.append(dict(population=condition, n_units=mean.shape[1],
            native_vector_lateral_harmonic=float(np.cos(2*np.deg2rad(preferred)).mean()),
            ring_vector_lateral_harmonic=float(np.cos(2*np.deg2rad(ring_preferred)).mean()),
            ring_argmax_lateral_harmonic=float(np.cos(2*np.deg2rad(peak)).mean()),
            median_ring_resultant=float(np.median(resultant)), two_lobed_fraction=float(two_lobed.mean()),
            median_native_vector_vs_ring_argmax_azimuth_difference=float(np.median(difference))))
        units.extend(dict(population=condition, unit=i, native_vector_azimuth_deg=preferred[i],
                           ring_vector_azimuth_deg=ring_preferred[i], ring_peak_azimuth_deg=peak[i],
                           ring_resultant=resultant[i], two_lobed=two_lobed[i]) for i in range(mean.shape[1]))
    pd.DataFrame(summaries).to_csv(OUT / "preferred_definition_check.csv", index=False)
    pd.DataFrame(units).to_csv(OUT / "preferred_definition_per_unit.csv", index=False)
    return summaries


def texture_convergence(features, responses, n_repeats=100):
    rng, rows = np.random.default_rng(20261022), []
    for n in [1, 2, 4, 8, 16, 32, 64]:
        for repeat in range(n_repeats):
            indices = rng.choice(len(features), 2*n, replace=False)
            first, second = indices[:n], indices[n:]
            rdm_a, rdm_b = pdist(features[first].mean(axis=0), "cosine"), pdist(features[second].mean(axis=0), "cosine")
            for condition, response in responses.items():
                pa, pb = pd_azimuth(response[first].mean(axis=0)), pd_azimuth(response[second].mean(axis=0))
                difference = np.abs((pa-pb+180) % 360-180)
                rows.append(dict(population=condition, n_scenes_per_half=n, repeat=repeat,
                    mt_rdm_pearson=float(pearsonr(rdm_a, rdm_b).statistic),
                    median_pd_difference_deg=float(np.median(difference)),
                    fraction_pd_difference_over45=float(np.mean(difference > 45))))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "independent_scene_convergence.csv", index=False)
    return result


def comparison_statistics(variants, responses):
    rows, curves, preferences = [], [], []
    for mode, features in variants.items():
        for n in ([32, 128] if mode == "original" else [32]):
            mean = features[:n].mean(axis=0)
            ring = mean[RING]
            radius = np.linalg.norm(ring-ring.mean(axis=0), axis=1)
            rows.append(dict(mode=mode, n_scenes=n, population="MT", radius_cv=float(radius.std()/radius.mean())))
            curves.extend(dict(mode=mode, n_scenes=n, azimuth_deg=a, normalized_radius=r/radius.mean())
                          for a, r in zip(STIM[RING, 0], radius))
            for condition, response in responses[mode].items():
                preferred = pd_azimuth(response[:n].mean(axis=0))
                preferences.extend(dict(mode=mode, n_scenes=n, population=condition, unit=i, pd_azimuth_deg=a)
                                   for i, a in enumerate(preferred))
                rows.append(dict(mode=mode, n_scenes=n, population=condition,
                                 lateral_preference_second_harmonic=float(np.cos(2*np.deg2rad(preferred)).mean()),
                                 axial_preference_concentration=float(np.abs(np.exp(2j*np.deg2rad(preferred)).mean()))))
    pd.DataFrame(rows).to_csv(OUT / "held_fixed_readout_sensitivity.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "mt_centroid_radius_curves.csv", index=False)
    pd.DataFrame(preferences).to_csv(OUT / "fixed_model_preferred_directions.csv", index=False)
    return pd.DataFrame(rows)


def diagnostics_figure(statistics, speeds, directions, grating, convergence, comparison):
    base.plotting.style.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(19, 11))
    fig.subplots_adjust(left=.08, right=.97, bottom=.08, top=.93, wspace=.42, hspace=.55)
    for azimuth, color in [(0, "#666666"), (90, "#1B9E77"), (270, "#D95F02")]:
        subset = statistics[statistics.azimuth_deg == azimuth].groupby("time_s")
        axes[0, 0].plot(subset.n_visible.mean().index*1000, subset.n_visible.mean(), marker="o", lw=2.5,
                        color=color, label=f"{azimuth} deg")
        axes[0, 1].plot(subset.rms_contrast.mean().index*1000, subset.rms_contrast.mean(), marker="o", lw=2.5,
                        color=color, label=f"{azimuth} deg")
    axes[0, 0].set(title="Visible dot count changes during motion", xlabel="Time (ms)", ylabel="Dots in aperture")
    axes[0, 1].set(title="Retinal contrast is heading-dependent", xlabel="Time (ms)", ylabel="RMS contrast")
    axes[0, 0].legend(frameon=False)
    dot_speed = pd.read_csv(OUT / "visible_dot_displacements.csv").speed_px_frame.to_numpy()
    axes[0, 2].hist(dot_speed, bins=np.geomspace(.005, 10, 45), color=".55",
                    weights=np.full(len(dot_speed), 100/len(dot_speed)))
    axes[0, 2].axvline(1, color="#1B9E77", lw=2.5, label="Slow MT bank")
    axes[0, 2].axvline(6, color="#7570B3", lw=2.5, label="Fast MT bank")
    axes[0, 2].set(title="Retinal motion versus MT speed tuning", xlabel="Displacement (pixels/frame)",
                   ylabel="Visible dots (%)", xscale="log", xlim=(.005, 10),
                   xticks=[.01, .1, 1, 6], xticklabels=["0.01", "0.1", "1", "6"])
    axes[0, 2].legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(.5, 1.12), ncol=2)
    for condition, label, color in base.plotting.SPECS:
        table = convergence[convergence.population == condition].groupby("n_scenes_per_half")
        x = np.array(list(table.groups))
        median = table.median_pd_difference_deg.median()
        lo = table.median_pd_difference_deg.quantile(.025)
        hi = table.median_pd_difference_deg.quantile(.975)
        axes[1, 0].plot(x, median, marker="o", lw=2.5, color=color, label=label)
        axes[1, 0].fill_between(x, lo, hi, color=color, alpha=.18)
    axes[1, 0].set(xscale="log", title="Fixed-model texture sensitivity", xlabel="Independent scenes per estimate",
                   ylabel="Median preferred-angle difference (deg)")
    axes[1, 0].legend(frameon=False, fontsize=11)
    curves = pd.read_csv(OUT / "mt_centroid_radius_curves.csv")
    for mode, n, label, color in [("original", 32, "Original: 32 scenes", "#777777"),
                                 ("original", 128, "Original: 128 scenes", "#222222"),
                                 ("centered", 32, "Time-centered: 32 scenes", "#1B9E77"),
                                 ("slow", 32, "Slow: 32 scenes", "#7570B3")]:
        data = curves[(curves["mode"] == mode) & (curves.n_scenes == n)]
        axes[1, 1].plot(*base.plotting.style.closed_curve(data.azimuth_deg, data.normalized_radius),
                        lw=2.5, marker="o", ms=4, label=label, color=color)
    axes[1, 1].set(title="High-dimensional MT ring geometry", xlabel="Heading azimuth (deg)", ylabel="Centroid distance / mean")
    axes[1, 1].legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(.5, 1.12), ncol=2)
    data = pd.read_csv(OUT / "fixed_model_preferred_directions.csv")
    bins = np.arange(0, 361, 30)
    for mode, n, label, color in [("original", 32, "Original: 32 scenes", "#777777"),
                                 ("original", 128, "Original: 128 scenes", "#222222"),
                                 ("centered", 32, "Time-centered", "#1B9E77"), ("slow", 32, "Slow", "#7570B3")]:
        subset = data[(data["mode"] == mode) & (data.n_scenes == n) & (data.population == "Uniform-L2")]
        axes[1, 2].hist(subset.pd_azimuth_deg, bins=bins, histtype="step", lw=2.3,
                        weights=np.full(len(subset), 100/len(subset)), label=label, color=color)
    axes[1, 2].set(title="Uniform-L2: fixed learned weights", xlabel="Preferred azimuth (deg)", ylabel="Units (%)")
    axes[1, 2].legend(frameon=False, fontsize=10)
    for i, ax in enumerate(axes.ravel()):
        base.plotting.style.style_axis(ax)
        base.plotting.style.panel(ax, chr(ord("a")+i), x=-.15, y=1.13)
    base.savefig(fig, OUT, "movie_v1_mt_stimulus_and_sampling_diagnostics")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = sh.MovieConfig()
    model = FullStimulusCoverageMT()
    start = time.monotonic()
    original = sh.self_motion_movie(90, 0, seed=90000, config=config)
    np.testing.assert_allclose(render_times(90, 0, 90000, np.arange(config.frames)/config.fps, config),
                               original, atol=1e-15, rtol=1e-14)
    centered_times = (np.arange(config.frames)-(config.frames-1)/2)/config.fps
    forward = render_times(90, 0, 90000, centered_times, config)
    backward = render_times(270, 0, 90000, centered_times, config)
    np.testing.assert_allclose(forward, backward[:, :, ::-1], atol=1e-13)
    sampling = audit_training_sampling()
    print("Training scene audit:", sampling, flush=True)
    statistics, motion_speeds = stimulus_statistics(config)
    training_speeds = training_speed_check(config)
    speeds, directions, grating = frontend_protocol(model)
    support = retinal_support_audit(model)
    energy = channel_calibration_and_energy(model)
    variants, responses = {}, {}
    for mode, n in [("original", 128), ("centered", 32), ("slow", 32)]:
        variants[mode] = evaluate_variant(model, config, mode, n)
        responses[mode] = {condition: project_fixed_readouts(variants[mode], condition, mode)
                           for condition, _, _ in base.plotting.SPECS}
    convergence = texture_convergence(variants["original"], responses["original"])
    definitions = preferred_definition_check(responses["original"])
    comparison = comparison_statistics(variants, responses)
    diagnostics_figure(statistics, speeds, directions, grating, convergence, comparison)
    summary = dict(training=sampling, seconds=time.monotonic()-start,
        render_parity_test_passed=True, centered_opposite_heading_time_reversal_test_passed=True,
        stimulus_displacement_percentiles_px_frame=np.quantile(motion_speeds.speed_px_frame, [.05, .5, .95]).tolist(),
        source=str(SOURCE), source_script_sha256=base.digest(Path(__file__)),
        retinal_support=support, mt_channel_energy=energy,
        actual_training_speeds=training_speeds,
        preferred_definition_check=definitions,
        interpretation="Diagnostic evaluation of held-fixed coverage-control weights; no retraining. "
                       "Time-centered trajectories change temporal scene statistics. Slow movies change speed. "
                       "Neither is a validated replacement model. Native 26 headings and original vector-sum definition retained.")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    write_report(statistics, convergence, comparison, summary)
    print(comparison.to_string(index=False), flush=True)
    print("Saved diagnostics:", OUT, flush=True)


def write_report(statistics, convergence, comparison, summary):
    report = ["# Movie V1-MT Sampling And Stimulus Diagnostics", "",
        "No existing movies, weights or figures were changed. These are diagnostic evaluations of "
        "the fixed coverage-control weights, not retrained alternative models.", "",
        "## Scene Sampling", "",
        "Both priors contain 6000 training movies with 6000 distinct scene seeds. Scenes change "
        "between training examples; dots persist coherently within each movie. Scene seeds, speeds "
        "and rotation nuisances are paired across priors. Evaluation uses common scenes across "
        "headings to reduce texture-confounding, then averages independent scenes. This is not "
        "training on a single scene.", "", "## Movie Statistics", "",
        "The original movies begin at the reference camera position and run forward in time for "
        "23/60 s. Near dots are only 2 scene-distance units away, whereas the camera moves "
        "1.53 units during evaluation (up to 2.30 during training). Projected dot counts and RMS "
        "contrast therefore vary systematically with forward/backward heading. This is valid "
        "perspective motion, but differs from a density-controlled display or an instantaneous "
        "analytic velocity field; increasing training sample count does not remove it.", "",
        "| Heading | Visible dots: first frame | Visible dots: last frame | RMS: first | RMS: last |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for angle in [0, 90, 180, 270]:
        table = statistics[statistics.azimuth_deg == angle].groupby("frame").mean(numeric_only=True)
        first, last = table.iloc[0], table.iloc[-1]
        report.append(f"| {angle} | {first.n_visible:.1f} | {last.n_visible:.1f} | "
                      f"{first.rms_contrast:.4f} | {last.rms_contrast:.4f} |")
    report += ["", "## Front-End Units", "",
        "The released one-scale MT bank has a static channel, six directions at 1 pixel/frame, "
        "and twelve offset directions at 6 pixels/frame. These are pixel/time units, not world "
        "translation speeds. V1 also has 28 nonuniformly placed steering directions. Original "
        "calibration targets were checked previously, but that does not establish direction/speed "
        "isotropy for these stimuli, nor validate degree/pixel calibration against the previous "
        "analytic-flow MT model. The new grating protocol measures population direction gain at "
        "each speed and saves all channel responses.", "",
        f"Visible-dot mid-movie displacement percentiles (5, 50, 95%): "
        f"{summary['stimulus_displacement_percentiles_px_frame']} pixels/frame.", "",
        f"The static, 1-pixel/frame and 6-pixel/frame channel groups contribute "
        f"{100*summary['mt_channel_energy']['static_squared_vector_fraction']:.1f}%, "
        f"{100*summary['mt_channel_energy']['slow_squared_vector_fraction']:.1f}%, and "
        f"{100*summary['mt_channel_energy']['fast_squared_vector_fraction']:.1f}% of squared MT "
        "vector magnitude, respectively. This includes baseline activity and is not a measure of "
        "information carried by each group. The per-channel preferred-grating calibration table "
        "checks gain separately from this stimulus-speed mismatch.", "",
        f"After removing the heading-averaged horizontal-ring response, the static/slow/fast "
        f"fractions of squared heading-dependent variation are "
        f"{100*summary['mt_channel_energy']['static_centered_ring_signal_fraction']:.1f}%, "
        f"{100*summary['mt_channel_energy']['slow_centered_ring_signal_fraction']:.1f}%, "
        f"{100*summary['mt_channel_energy']['fast_centered_ring_signal_fraction']:.1f}%. Thus the "
        "static channel does not dominate heading-dependent geometry merely because it dominates "
        "the uncentered vector norm. This is response variation, not Fisher information.", "",
        "## Spatial Support And Aperture", "",
        f"The full finite filtering support spans {summary['retinal_support']['bounding_support_width_pixels']} "
        f"pixels in a 51-pixel image. {100*summary['retinal_support']['fraction_centers_intersecting_surround']:.1f}% "
        "of the wide-coverage centers have support intersecting the fixed gray surround. These "
        "are bounding-support counts, not Gaussian-weighted RF mass, but show why padding is "
        "an aperture-edge control rather than a definitive replacement model. A physically "
        "calibrated larger retinal image and/or a better matched motion-speed bank should be "
        "tested before interpreting the wide-coverage trained allocation.", "",
        "## Evaluation Convergence", "",
        "Intervals below are 2.5-97.5% empirical quantiles over random disjoint scene subsets from "
        "the 128-scene evaluation bank (100 repeats), not independent experimental replicates.", "",
        "| Population | Scenes per half | MT RDM r | Median unit PD discrepancy (deg) | 95% subset range |",
        "| --- | ---: | ---: | ---: | --- |"]
    for condition, _, _ in base.plotting.SPECS:
        for n in [1, 8, 32, 64]:
            table = convergence[(convergence.population == condition) & (convergence.n_scenes_per_half == n)]
            low, high = table.median_pd_difference_deg.quantile([.025, .975])
            report.append(f"| {condition} | {n} | {table.mt_rdm_pearson.median():.4f} | "
                          f"{table.median_pd_difference_deg.median():.2f} | [{low:.2f}, {high:.2f}] |")
    report += ["", "## Held-Fixed Model Sensitivity", "",
        "Preferred directions retain the manuscript's native-grid vector sum. Original evaluation "
        "is compared at 32 and 128 scenes; centered and slow evaluations use the first 32 matched "
        "scene seeds. Centering camera times around zero makes forward/backward movies exact "
        "time reversals for the same scene (tested), rather than viewing two different "
        "one-sided segments of the trajectory. Slowing uses world speed 1 instead of 4. These "
        "change evaluation stimuli only; they are not evidence about properly retrained models.", "",
        "| Evaluation | Scenes | Population | Radius CV | Lateral preference harmonic |",
        "| --- | ---: | --- | ---: | ---: |"]
    for row in comparison.itertuples():
        radius = f"{row.radius_cv:.4f}" if np.isfinite(row.radius_cv) else "-"
        allocation = f"{row.lateral_preference_second_harmonic:.4f}" if np.isfinite(row.lateral_preference_second_harmonic) else "-"
        report.append(f"| {row.mode} | {row.n_scenes} | {row.population} | {radius} | {allocation} |")
    report += ["", "## What This Does Not Establish", "",
        "More training examples could reduce nuisance-driven learning and should eventually be "
        "tested with held-out reconstructions and replicated sample-size sweeps. This diagnostic "
        "does not perform that retraining. All original NMF fits reached their iteration cap; "
        "optimizer convergence is another unresolved issue. No target-like preferred distribution "
        "was used to select scenes, seeds or parameters.", ""]
    report += ["## Preferred-Direction Definition Check", "",
        "The larger-scene evaluation was also checked with the zero-elevation ring's argmax "
        "and vector sum, in addition to the primary full native-grid vector sum. A positive "
        "second harmonic indicates lateral bias; changing definitions does not recover a strong "
        "lateral bias. Ring resultant lengths include baseline and are not directly comparable "
        "to full-sphere resultant lengths.", "",
        "| Population | Native vector harmonic | Ring vector harmonic | Ring argmax harmonic | Median ring resultant |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for row in summary["preferred_definition_check"]:
        report.append(f"| {row['population']} | {row['native_vector_lateral_harmonic']:.4f} | "
                      f"{row['ring_vector_lateral_harmonic']:.4f} | {row['ring_argmax_lateral_harmonic']:.4f} | "
                      f"{row['median_ring_resultant']:.4f} |")
    report += ["", "## Actual Training-Movie Speed Check", "",
        "These checks use the saved headings, world speeds, rotations and scene seeds for 64 "
        "evenly indexed movies per prior, measuring visible-dot displacement at the middle of "
        "each clip. Quantiles pool visible dots; they are not an exhaustive audit of all 6000 movies.", "",
        "| Prior | Median pixels/frame | 95th percentile | Fraction below 1 pixel/frame |",
        "| --- | ---: | ---: | ---: |"]
    for condition, row in summary["actual_training_speeds"].items():
        report.append(f"| {condition} | {row['displacement_percentiles_px_frame'][1]:.3f} | "
                      f"{row['displacement_percentiles_px_frame'][2]:.3f} | "
                      f"{100*row['fraction_below_1_px_frame']:.1f}% |")
    (OUT / "REPORT.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
