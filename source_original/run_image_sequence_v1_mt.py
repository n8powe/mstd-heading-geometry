#!/usr/bin/env python3
"""Validate the movie-driven SH model and optionally train new downstream NMF.

Default: a small, explicitly labeled pilot, NOT a manuscript-scale replication.
Use --mode full for 6000 movies/condition, 14x64 NMF units, max_iter=800.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mstd-movie-v1-mt-mpl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import NMF

import simoncelli_heeger_movie_frontend as sh
import simoncelli_mt_nmf_publication as plotting

ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = plotting.style.OUT / "image_sequence_v1_mt_20261021"
OFFICIAL_URL = "https://www.cns.nyu.edu/~eero/MTmodel/MTmodel.zip"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def savefig(fig, directory, stem):
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(directory / f"{stem}.{ext}", bbox_inches="tight", pad_inches=.12,
                    dpi=240 if ext == "png" else None)
    plt.close(fig)


def protocol_checks(model, directory, movie_config):
    directions = np.arange(0, 360, 15.)
    direction_response = np.array([model.center(model.transform(
        sh.drifting_grating((37, 37, 39), direction=np.deg2rad(d)))).mean(axis=0)
        for d in directions])
    speed = np.array([0, .125, .25, .5, 1, 2, 4, 6, 8.])
    speed_response = np.array([model.center(model.transform(
        sh.drifting_grating((37, 37, 39), speed=s))).mean(axis=0) for s in speed])
    contrast = np.r_[0, np.geomspace(.01, 1, 9)]
    contrast_response = np.array([model.center(model.transform(
        sh.drifting_grating((37, 37, 39), contrast=c))).mean(axis=0) for c in contrast])
    # A common velocity (1 px/frame to the right) drives both plaid components.
    sf = .2173/np.sqrt(2)
    plaid_response = []
    for d in directions:
        first = sh.drifting_grating((37, 37, 39), direction=np.deg2rad(d+60),
                                   speed=.5, contrast=.5, sf=sf)
        second = sh.drifting_grating((37, 37, 39), direction=np.deg2rad(d-60),
                                    speed=.5, contrast=.5, sf=sf)
        plaid_response.append(model.center(model.transform(first+second-.5)).mean(axis=0))
    plaid_response = np.array(plaid_response)
    peak_direction = directions[np.argmax(direction_response[:, 1])]
    if abs((peak_direction+180) % 360-180) > 30:
        raise ValueError("Right-preferring MT unit failed the image-motion sign check")
    blank = float(contrast_response[0, 1])
    assert abs(blank-.1) < 1e-6
    movie_examples, output_examples, example_statistics = [], [], []
    for az, name in [(0, "right"), (90, "forward"), (270, "backward")]:
        movie = sh.self_motion_movie(az, 0, seed=41, config=movie_config)
        stages = model.transform(movie, return_stages=True)
        movie_examples.append(movie)
        output_examples.append(stages["mt_pattern"].mean(axis=2))
        imageio.mimsave(directory / f"self_motion_{name}_az{az}_el0.gif",
                        list(np.moveaxis(np.rint(movie*255).astype(np.uint8), 2, 0)),
                        duration=1000/movie_config.fps, loop=0)
        np.savez_compressed(directory / f"self_motion_{name}_stages.npz", movie=movie, **stages)
        example_statistics.append(dict(heading_deg=az, frame_rms_contrast=movie.std(axis=(0, 1)).tolist(),
                                       mt_length=float(np.linalg.norm(stages["mt_pattern"].mean(axis=2)))))
    np.savez_compressed(directory / "frontend_validation_source.npz", direction_deg=directions,
                         grating_response=direction_response, plaid_response=plaid_response,
                         speed_px_per_frame=speed, speed_response=speed_response,
                         contrast=contrast, contrast_response=contrast_response,
                         v1_directions=model.v1_directions, mt_velocities=model.mt_velocities,
                         mt_v1_weights=model.mt_weights)
    plotting.style.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.subplots_adjust(wspace=.38, hspace=.65, left=.07, right=.97, top=.90, bottom=.08)
    for j, (name, movie) in enumerate(zip(["Rightward translation", "Forward translation", "Backward translation"], movie_examples)):
        axes[0, j].imshow(movie[:, :, movie.shape[2]//2], cmap="gray", vmin=0, vmax=1,
                           interpolation="nearest")
        axes[0, j].set_title(name)
        axes[0, j].set_axis_off()
    axes[1, 0].plot(directions, direction_response[:, 1], label="Grating", color="#333333")
    axes[1, 0].plot(directions, plaid_response[:, 1], label="Plaid", color="#1B9E77")
    axes[1, 0].set(xlabel="Image-motion direction (deg)", ylabel="MT response", title="Pattern-direction check",
                    xticks=[0, 90, 180, 270, 360], xlim=(0, 360))
    axes[1, 0].legend(frameon=False, loc="upper right")
    axes[1, 1].plot(speed, speed_response[:, 1], color="#7570B3", marker="o")
    axes[1, 1].set(xlabel="Grating speed (pixels/frame)", ylabel="MT response", title="Speed tuning")
    axes[1, 2].plot(contrast, contrast_response[:, 1], color="#D95F02", marker="o")
    axes[1, 2].set(xlabel="Grating contrast", ylabel="MT response", title="Contrast response")
    for ax in axes[1]:
        plotting.style.style_axis(ax)
    for letter, ax in zip("abcdef", axes.ravel()):
        plotting.style.panel(ax, letter, x=-.12)
    fig.suptitle("Movie-driven V1-MT: implementation checks", fontsize=18, fontweight="normal")
    savefig(fig, directory, "v1_mt_frontend_validation")
    summary = dict(blank_response=blank,
                   preferred_grating_direction_deg=float(directions[np.argmax(direction_response[:, 1])]),
                   preferred_plaid_direction_deg=float(directions[np.argmax(plaid_response[:, 1])]),
                   preferred_grating_speed_px_per_frame=float(speed[np.argmax(speed_response[:, 1])]),
                   contrast_response_monotone=bool(np.all(np.diff(contrast_response[:, 1]) >= -1e-4)),
                   example_statistics=example_statistics)
    (directory / "frontend_validation.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def sample_training_stimuli(condition, samples, seed, rotation_max_rad_s=.1):
    if not np.isfinite(rotation_max_rad_s) or rotation_max_rad_s < 0:
        raise ValueError("Rotation bound must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    # Generate nuisance variables first so their paired realizations match across priors.
    speed = rng.uniform(3, 6, samples)
    rotation = rng.uniform(-rotation_max_rad_s, rotation_max_rad_s, (samples, 3))
    texture_seed = rng.integers(0, 2**31-1, samples)
    if condition == "Uniform-L2":
        azimuth = rng.uniform(0, 360, samples)
        elevation = rng.uniform(-89, 89, samples)
    else:
        with np.load(plotting.PRIOR) as z:
            mass = z["joint_probability_mass"].astype(float)
            az = z["joint_by_speed_az_bin_centers"].astype(float)
            el = z["joint_by_speed_el_bin_centers"].astype(float)
        assert mass.shape == (len(az), len(el)) and np.all(mass >= 0)
        i, j = np.unravel_index(rng.choice(mass.size, samples, p=mass.ravel()/mass.sum()), mass.shape)
        azimuth = (az[i]+rng.uniform(-2.5, 2.5, samples)) % 360
        elevation = np.clip(el[j]+rng.uniform(-2.5, 2.5, samples), -89, 89)
    return pd.DataFrame(dict(azimuth_deg=azimuth, elevation_deg=elevation,
                             speed=speed, rotation_x=rotation[:, 0], rotation_y=rotation[:, 1],
                             rotation_z=rotation[:, 2], texture_seed=texture_seed))


def evaluate(model, config, directory, n_textures):
    path = directory / "evaluation_mt.npz"
    if path.exists():
        with np.load(path) as z:
            return z["X"], z["per_texture_X"]
    per_texture = []
    for repeat in range(n_textures):
        rows = []
        start = time.monotonic()
        for a, e in plotting.STIM:
            movie = sh.self_motion_movie(a, e, seed=90000+repeat, config=config)
            rows.append(sh.mt_feature_vector(model, movie))
        per_texture.append(rows)
        print(f"Evaluation texture {repeat+1}/{n_textures}: {time.monotonic()-start:.1f}s", flush=True)
    per_texture = np.array(per_texture)
    mean = per_texture.mean(axis=0)
    np.savez_compressed(path, X=mean, per_texture_X=per_texture, stimulus_grid=plotting.STIM,
                         azimuth_deg=plotting.AZ, elevation_deg=plotting.EL)
    return mean, per_texture


def train(model, config, condition, directory, evaluation, args, stimuli=None):
    condition_dir = directory / condition
    condition_dir.mkdir(exist_ok=True)
    if stimuli is None:
        stimuli = sample_training_stimuli(condition, args.samples, args.seed, args.rotation_max_rad_s)
    elif len(stimuli) != args.samples:
        raise ValueError("Saved stimulus table must match the requested training sample count")
    stimuli.to_csv(condition_dir / "training_stimuli.csv", index=False)
    path = condition_dir / "training_mt.npy"
    complete = condition_dir / "training_complete.json"
    progress_path = condition_dir / "training_progress.json"
    movies_path = condition_dir / "training_movie_luminance.npy"
    if not complete.exists():
        if path.exists():
            if not progress_path.exists():
                raise RuntimeError("Incomplete cache has no checkpoint; use a new --out folder")
            x = np.load(path, mmap_mode="r+")
            next_row = json.loads(progress_path.read_text())["next_row"]
        else:
            x = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64,
                                          shape=(args.samples, evaluation.shape[1]))
            next_row = 0
        movie_bank = None
        if args.save_training_movies:
            if movies_path.exists():
                movie_bank = np.load(movies_path, mmap_mode="r+")
            elif next_row:
                raise RuntimeError("Movie bank is missing from an existing checkpoint")
            else:
                movie_bank = np.lib.format.open_memmap(movies_path, mode="w+", dtype=np.float64,
                    shape=(args.samples, config.size, config.size, config.frames))
        progress_path.write_text(json.dumps(dict(next_row=next_row))+"\n")
        start = time.monotonic()
        for i, row in stimuli.iloc[next_row:].iterrows():
            movie = sh.self_motion_movie(row.azimuth_deg, row.elevation_deg, row.speed,
                                         [row.rotation_x, row.rotation_y, row.rotation_z],
                                         seed=int(row.texture_seed), config=config)
            x[i] = sh.mt_feature_vector(model, movie)
            if movie_bank is not None:
                movie_bank[i] = movie
            if (i+1) % 100 == 0 or i+1 == args.samples:
                x.flush()
                if movie_bank is not None:
                    movie_bank.flush()
                temporary = progress_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(dict(next_row=int(i+1)))+"\n")
                temporary.replace(progress_path)
                print(f"{condition}: rendered/encoded {i+1}/{args.samples} movies", flush=True)
        x.flush()
        if movie_bank is not None:
            del movie_bank
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Training MT features are invalid")
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=1e-10)
        complete.write_text(json.dumps(dict(seconds=time.monotonic()-start,
                                            shape=list(x.shape)))+"\n")
    else:
        x = np.load(path, mmap_mode="r")
    responses, logs = [], []
    for run in range(args.runs):
        path = condition_dir / f"nmf_run_{run+1:02d}.npz"
        if path.exists():
            with np.load(path) as z:
                response, metadata = z["response"], json.loads(str(z["metadata"]))
        else:
            print(f"{condition}: starting NMF {run+1}/{args.runs} "
                  f"({args.samples} movies, {args.components} components)", flush=True)
            fit = NMF(n_components=args.components, init="random", solver="cd", beta_loss="frobenius",
                       tol=1e-4, max_iter=args.max_iter, random_state=12+run)
            start = time.monotonic()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                coefficients = fit.fit_transform(x)
            response = sh.mix_channels(evaluation, fit.components_)
            assert np.isfinite(response).all() and np.isfinite(fit.components_).all()
            assert np.isfinite(coefficients).all() and np.min(coefficients) >= 0
            metadata = dict(condition=condition, run=run+1, seed=12+run, iterations=fit.n_iter_,
                            reconstruction_error=float(fit.reconstruction_err_),
                            seconds=time.monotonic()-start,
                            warnings=list(dict.fromkeys(str(w.message) for w in caught)))
            np.savez_compressed(path, W=fit.components_, coefficients=coefficients, response=response,
                                metadata=json.dumps(metadata))
            print(f"{condition}: NMF {run+1}/{args.runs}, {fit.n_iter_} iterations, "
                  f"{metadata['seconds']:.1f}s", flush=True)
        responses.append(response)
        logs.append(metadata)
        (condition_dir / "training_log.json").write_text(json.dumps(logs, indent=2)+"\n")
    response = np.hstack(responses)
    np.savez_compressed(condition_dir / "population.npz", response=response, stimulus_grid=plotting.STIM,
                         run_id=np.repeat(np.arange(1, args.runs+1), args.components))
    (condition_dir / "training_log.json").write_text(json.dumps(logs, indent=2)+"\n")
    return response, logs


def summaries(response, directory):
    native = np.array([i for i, (a, e) in enumerate(plotting.STIM)
                       if (abs(e) == 90 and a == 0) or (abs(e) != 90 and a % 45 == 0)])
    pd_az, pd_el = plotting.preferred_directions_poledup(plotting.STIM[native], response[native],
                                                       baseline_subtract="none")
    widths = plotting.fwhm_beyeler_style(plotting.STIM, response, width_method="fixed_el", fixed_elevation=0.,
                                        fine_deg=.5, rectify=True, use_baseline=True, baseline_mode="p10",
                                        baseline_pct=10., min_dynamic_range=1e-3)
    frame = pd.DataFrame(dict(PD_az_plot_deg=pd_az, PD_el_plot_deg=pd_el, FWHM_width_deg=widths))
    fisher = plotting.fisher_dict_from_response(response, plotting.AZ, plotting.EL)["F_azimuth"]
    cube = response.reshape(len(plotting.EL), len(plotting.AZ), -1)
    rdms = np.array([squareform(pdist(r, metric="cosine")) for r in cube])
    frame.to_csv(directory / "tuning_summary.csv", index=False)
    np.savez_compressed(directory / "analysis_source.npz", response=response, preferred_azimuth_deg=pd_az,
                         preferred_elevation_deg=pd_el, width_deg=widths, fisher_constant_variance=fisher,
                         cosine_rdms=rdms, azimuth_deg=plotting.AZ, elevation_deg=plotting.EL)
    return dict(frame=frame, fisher=fisher, rdms=rdms)


def training_distribution_figure(directory, config, args):
    plotting.style.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    fig.subplots_adjust(left=.09, right=.98, bottom=.09, top=.92, wspace=.4, hspace=.65)
    summaries = {}
    for row, (condition, label, color) in enumerate(plotting.SPECS):
        stimuli = pd.read_csv(directory / condition / "training_stimuli.csv")
        axes[row, 0].hist(stimuli.azimuth_deg, bins=np.arange(0, 361, 15), color=color,
                           weights=np.full(len(stimuli), 100/len(stimuli)), edgecolor="white", lw=.5)
        axes[row, 0].set(title=label, xlabel="Heading azimuth (deg)", ylabel="Movies (%)",
                         xlim=(0, 360), xticks=[0, 90, 180, 270, 360])
        axes[row, 1].hist(stimuli.elevation_deg, bins=np.arange(-90, 91, 10), color=color,
                           weights=np.full(len(stimuli), 100/len(stimuli)), edgecolor="white", lw=.5)
        axes[row, 1].set(title="Elevation sampling", xlabel="Heading elevation (deg)", ylabel="Movies (%)")
        rotation = stimuli[["rotation_x", "rotation_y", "rotation_z"]].to_numpy()
        rotation_deg = np.rad2deg(rotation)
        for j, (axis_name, c) in enumerate(zip(["x", "y", "z"], ["#7570B3", "#333333", "#D95F02"])):
            axes[row, 2].hist(rotation_deg[:, j], bins=20, histtype="step", linewidth=2,
                               weights=np.full(len(stimuli), 100/len(stimuli)), label=axis_name, color=c)
        axes[row, 2].set(title="Small camera rotations", xlabel="Angular velocity (deg/s)", ylabel="Movies (%)")
        axes[row, 2].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.03))
        axes[row, 2].set_ylim(0, axes[row, 2].get_ylim()[1]*1.4)
        for ax in axes[row]:
            plotting.style.style_axis(ax)
        duration = (config.frames-1)/config.fps
        summaries[condition] = dict(n_movies=len(stimuli), n_distinct_texture_seeds=int(stimuli.texture_seed.nunique()),
                                    per_axis_max_abs_deg_s=np.abs(rotation_deg).max(axis=0).tolist(),
                                    max_accumulated_rotation_deg=float(np.linalg.norm(rotation_deg, axis=1).max()*duration),
                                    mean_accumulated_rotation_deg=float(np.linalg.norm(rotation_deg, axis=1).mean()*duration))
    first = pd.read_csv(directory / "Uniform-L2/training_stimuli.csv")
    second = pd.read_csv(directory / "Macaque/training_stimuli.csv")
    for column in ["speed", "rotation_x", "rotation_y", "rotation_z", "texture_seed"]:
        np.testing.assert_array_equal(first[column].to_numpy(), second[column].to_numpy())
    summaries["nuisance_pairing"] = "Speed, 3-axis angular velocity and initial scene seeds match exactly across priors"
    (directory / "training_stimulus_audit.json").write_text(json.dumps(summaries, indent=2)+"\n")
    savefig(fig, directory, "training_heading_and_rotation_distributions")
    movie = sh.self_motion_movie(90, 0, rotation=(args.rotation_max_rad_s,)*3, seed=41, config=config)
    imageio.mimsave(directory / "forward_with_small_3axis_rotation.gif",
                    list(np.moveaxis(np.rint(movie*255).astype(np.uint8), 2, 0)),
                    duration=1000/config.fps, loop=0)


def result_figure(data, directory, args):
    plotting.style.setup_style()
    fig, axes = plt.subplots(2, 4, figsize=(24, 11))
    fig.subplots_adjust(left=.075, right=.96, bottom=.09, top=.88, wspace=.68, hspace=.6)
    for row, (key, title, color) in enumerate(plotting.SPECS):
        plotting.panels(axes[row], data[key], title, color)
        for col, ax in enumerate(axes[row]):
            plotting.style.panel(ax, chr(ord("a")+row*4+col), x=-.15, y=1.16)
    label = "PILOT: " if args.mode == "pilot" else ""
    fig.suptitle(f"{label}luminance movies > V1 > MT > NMF\n"
                 f"{args.samples} training movies; {args.runs} runs x {args.components} components per prior",
                 fontsize=18, fontweight="normal")
    savefig(fig, directory, "image_sequence_v1_mt_nmf_tuning_results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["validate", "pilot", "full"], default="pilot")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--components", type=int)
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--eval-textures", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=51)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--fov", type=float, default=90.)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--rotation-max-rad-s", type=float, default=.1,
                        help="Uniform per-axis angular velocity bound; .1 rad/s is 5.73 deg/s")
    parser.add_argument("--save-training-movies", action="store_true",
                        help="Save the exact float64 luminance movies as memory-mappable arrays")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    full = args.mode == "full"
    for key, default in dict(samples=6000 if full else 96, runs=14 if full else 2,
                              components=64 if full else 16, max_iter=800 if full else 300).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if min(args.samples, args.runs, args.components, args.max_iter, args.eval_textures) < 1:
        parser.error("Counts and iteration limits must be positive")
    if not np.isfinite(args.rotation_max_rad_s) or args.rotation_max_rad_s < 0:
        parser.error("Rotation limit must be finite and nonnegative")
    config = replace(sh.MovieConfig(), size=args.image_size, frames=args.frames, fov_deg=args.fov)
    directory = args.out or OUT_BASE / args.mode
    directory.mkdir(parents=True, exist_ok=True)
    source_hashes = {str(p.relative_to(sh.REFERENCE)): digest(p) for p in sh.REFERENCE.rglob("*") if p.is_file()}
    provenance = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                      movie_config=asdict(config), original_archive=OFFICIAL_URL,
                      original_archive_sha256="201430ce6f659510b360a00d93293e2488c4d9a1472b5eb16415c52f7999a9fb",
                      reference_source_hashes=source_hashes, frontend_source_sha256=digest(Path(sh.__file__)),
                      prior_source_sha256=digest(plotting.PRIOR),
                      image_motion_convention="0=right, pi/2=up; distinct from heading azimuth",
                      heading_convention="90=forward, 270=backward, 0=right, 180=left, positive elevation=up",
                      front_end="Authors' released one-scale V1-complex/MT-pattern path; native 28 V1 and 19 MT channels",
                      input="Luminance sequences only; never ground-truth velocities",
                      additional_pre_nmf_normalization="Per-movie global MT L2 after averaging valid temporal responses",
                      training_rotations=dict(axes="camera x,y,z", units="radians/second", distribution="independent uniform",
                                               max_abs_per_axis_rad_s=args.rotation_max_rad_s),
                      evaluation_rotations="zero; translation-only headings",
                      calibration_caveat="Full MATLAB executable comparison unavailable; original C filters independently checked",
                      output_retinal_centers_deg=float(2*np.rad2deg(np.arctan((config.size-37)/2 /
                                        ((config.size-1)/(2*np.tan(np.deg2rad(config.fov_deg/2))))))),
                      uniform_prior="Angle-uniform azimuth/elevation, not solid-angle-uniform; matches existing legacy training")
    configuration = directory / "configuration.json"
    provenance = json.loads(json.dumps(provenance))
    if configuration.exists() and json.loads(configuration.read_text()) != provenance:
        raise RuntimeError("Existing cache has a different configuration; choose a new --out folder")
    configuration.write_text(json.dumps(provenance, indent=2)+"\n")
    model = sh.SimoncelliHeegerMovieMT()
    (directory / "calibration.json").write_text(json.dumps(model.calibration, indent=2)+"\n")
    validation = protocol_checks(model, directory, config)
    logs = []
    if args.mode != "validate":
        evaluation, textures = evaluate(model, config, directory, args.eval_textures)
        data = {}
        for key, _, _ in plotting.SPECS:
            response, condition_logs = train(model, config, key, directory, evaluation, args)
            data[key] = summaries(response, directory / key)
            logs.extend(condition_logs)
        result_figure(data, directory, args)
        training_distribution_figure(directory, config, args)
    report = ["# Image-Sequence V1-MT Implementation", "",
              f"Run type: **{args.mode.upper()}**. Existing analyses and model weights are unchanged.", "",
              "## What Changed", "",
              "A moving perspective camera renders a signed random-dot 3D scene into luminance movies. "
              "The V1-MT model receives only those image arrays, not velocity fields, heading labels, or depths. "
              "The authors' original spatial/temporal derivative filters, 28 V1 directions, "
              "19 MT velocities, steering, spatial pooling, nonlinearities, contrast calibration, "
              "and local divisive normalization are used. An optional downstream model is learned afresh "
              "from these MT responses; no legacy weights are reused.", "",
              "## Validation", "",
              f"Right-preferring MT unit: grating peak {validation['preferred_grating_direction_deg']:g} deg; "
              f"plaid peak {validation['preferred_plaid_direction_deg']:g} deg; "
              f"speed peak {validation['preferred_grating_speed_px_per_frame']:g} px/frame; "
              f"blank response {validation['blank_response']:.6f} (reference baseline 0.1). "
              f"Contrast response monotone: {validation['contrast_response_monotone']}.", "",
              "Run `python3 common_run_scripts/test_simoncelli_heeger_movie_frontend.py` for independent "
              "original-C filter parity, steering, sign, baseline, camera, and input-validation tests. "
              "MATLAB/Octave is not installed here; full end-to-end numerical identity to MATLAB "
              "is not yet certified. Sources are from the authors' 2005 release of the 1998 model. "
              "The sampled grating maximum need not fall exactly at the nominal direction: "
              "the supplied discrete V1/MT populations, normalization, finite filters, and phase "
              "averaging can produce a shallow displaced maximum. This displacement is reported, "
              "not corrected by relabeling directions or selecting a different seed.", "",
              "## Interpretation Limits", "",
              ("The pilot is a functional test, not a generalization result for the manuscript. "
               "A full-size training run, convergence checks, stimulus/texture replication, and "
               "resolution/temporal-scale/contrast controls are still required. " if args.mode != "full" else
               f"Full-size training used {args.samples} movies per prior and {args.runs} runs of "
               f"{args.components} components ({args.runs*args.components} units per prior). "
               "This is not itself proof of generalization: convergence and resolution/temporal-scale/contrast "
               "controls remain important. ") + "All runs are retained. "
              "The original implementation's native MT bank has 19 velocity channels, not the 144 "
              "channels of the older flow-based approximation. Its built-in local divisive "
              "normalization is distinct from the additional per-stimulus global L2 before NMF. "
              "Valid convolutions remove 18 pixels per edge: the displayed input is 90 degrees "
              "by default, but MT receptive-field centers occupy only the inner part of that image. "
              "The full receptive-field supports extend into the surrounding image. The renderer uses "
              "a calibrated 90-degree camera, not the legacy focal-length-16/15-pixel camera. "
              "Dots can enter/leave the view physically; they do not wrap or get heading-specific "
              "contrast equalization. Initial scene is paired across evaluation headings, and "
              "independent textures are averaged. Movies/angle/depth arrays are saved for audit.", ""]
    report += ["## Training Movies", "",
               f"Training uses independent per-axis angular velocities uniform in "
               f"[-{args.rotation_max_rad_s:g}, +{args.rotation_max_rad_s:g}] rad/s "
               f"(+-{np.rad2deg(args.rotation_max_rad_s):.2f} deg/s). "
               f"Over {(config.frames-1)/config.fps:.3f} s between first and last frames, "
               f"the maximum possible net rotation is "
               f"{np.rad2deg(np.sqrt(3)*args.rotation_max_rad_s*(config.frames-1)/config.fps):.2f} deg. "
               "The same nuisance draws are paired across priors. Evaluation uses zero rotation. "
               f"Evaluation averages {args.eval_textures} independent scene realizations per heading. "
               "Training movies have independently drawn scenes; each condition uses its own heading draws.", ""]
    if args.save_training_movies:
        report += ["Each condition's `training_movie_luminance.npy` contains the exact float64 "
                   "luminance arrays passed to V1, indexed by `training_stimuli.csv`. Load using "
                   "`np.load(path, mmap_mode='r')` to inspect clips without loading the complete bank.", ""]
    if logs:
        capped = sum(log["iterations"] >= args.max_iter for log in logs)
        report += [f"NMF runs reaching the iteration limit: {capped}/{len(logs)}. "
                   "Iteration-capped fits are not described as converged.", ""]
    report += ["## Full Run", "", "```sh",
               "python3 common_run_scripts/run_image_sequence_v1_mt.py --mode full",
               "```", "", "This defaults to 6000 movies for each prior, 14 runs of 64 NMF "
               "components, and 800 iterations, in a separate full-run folder. Original "
               "movie-driven source and training caches cannot be mixed across configurations.", "",
               "Source: https://www.cns.nyu.edu/~lcv/MTmodel/", ""]
    (directory / "REPORT.md").write_text("\n".join(report))
    print("Completed:", directory, flush=True)


if __name__ == "__main__":
    main()
