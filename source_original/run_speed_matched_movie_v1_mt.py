#!/usr/bin/env python3
"""Validate a speed-matched SH front end, then retrain both centered-movie priors."""
from __future__ import annotations

import argparse
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mstd-movie-v1-mt-mpl")

import numpy as np
import pandas as pd

import run_image_sequence_v1_mt as base
import simoncelli_heeger_movie_frontend as sh
from image_sequence_v1_mt_coverage import FullStimulusCoverageMT
import speed_matched_movie_frontend as matched

OUT = base.OUT_BASE / "motion_tuned_centered_retrained"
SOURCE = base.OUT_BASE / "coverage90_control"
N_FEATURES = 225*25


def make_model():
    return FullStimulusCoverageMT(matched.make_model())


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2)+"\n")
    temporary.replace(path)


def validate_frontend(model, directory):
    core = model.original
    blank = core.transform(np.full((51, 51, 24), .5))
    np.testing.assert_allclose(blank, .1, atol=2e-7)
    angles = np.arange(0, 360, 15)
    speeds = np.geomspace(.015625, 3, 31)
    direction_responses, v1_direction_responses, velocity_responses, checks = [], [], [], []
    for bank, nominal_speed in enumerate([.25, .5, 1.]):
        direction = []
        v1_direction = []
        for angle in angles:
            stages = core.transform(sh.drifting_grating((37, 37, 39), direction=np.deg2rad(angle),
                                                       speed=nominal_speed, sf=.15), return_stages=True)
            direction.append(core.center(stages["mt_pattern"]).mean(axis=0))
            v1_direction.append(core.center(stages["v1_complex"]).mean(axis=0))
        direction = np.array(direction)
        direction_responses.append(direction)
        v1_direction_responses.append(v1_direction)
        velocity = np.array([core.center(core.transform(sh.drifting_grating((37, 37, 39), speed=s,
                               sf=.15))).mean(axis=0) for s in speeds])
        velocity_responses.append(velocity)
        for j in range(8):
            channel = 1+8*bank+j
            preferred = angles[np.argmax(direction[:, channel])]
            target = j*45
            error = abs((preferred-target+180) % 360-180)
            if error > 30:
                raise ValueError(f"Direction check failed for MT channel {channel}: {error} deg")
            peak_index = int(np.argmax(direction[:, channel]))
            preferred_response = float(direction[peak_index, channel])
            opposite_response = float(direction[(peak_index+12) % 24, channel])
            selectivity = (preferred_response-opposite_response)/(preferred_response+opposite_response+1e-15)
            if selectivity < .4:
                raise ValueError(f"Insufficient direction selectivity for channel {channel}: {selectivity:.3f}")
            checks.append(dict(channel=channel, nominal_speed=nominal_speed, nominal_angle=target,
                measured_direction_peak_deg=float(preferred), direction_error_deg=float(error),
                preferred_direction_response=preferred_response, opposite_direction_response=opposite_response,
                preferred_opposite_selectivity=selectivity))
        peak = float(speeds[np.argmax(velocity[:, 1+8*bank])])
        if not .4 < peak/nominal_speed < 3:
            raise ValueError("Speed tuning is inconsistent with the nominal bank")
    np.savez_compressed(directory / "frontend_protocol_source.npz", angles_deg=angles,
        tested_speeds_px_frame=speeds, mt_direction_response=direction_responses,
        v1_direction_response=v1_direction_responses, mt_speed_response=velocity_responses,
        nominal_velocities=core.mt_velocities, v1_directions=core.v1_directions)
    pd.DataFrame(checks).to_csv(directory / "frontend_tuning_validation.csv", index=False)
    atomic_json(directory / "frontend_validation.json", dict(blank_response=float(blank.mean()),
        contrast_calibration_error=core.calibration["contrast_target_error"],
        reference_speed_px_frame=.25, reference_grating_response=float(core.transform(
            (sh.drifting_grating((37, 37, 39), speed=.25)+1)/2)[..., 1].mean()),
        direction_and_speed_checks_passed=True,
        minimum_required_preferred_opposite_selectivity=.4,
        fixed_spatial_frequency_cycles_pixel=.15,
        note="Finite filters and normalization can shift peaks relative to nominal speeds. "
             "V1 steering/filter basis is retained; V1 and MT gain calibration uses the matched reference."))


def evaluate(model, config, directory, n_textures):
    dimensions = {"v1": 6300, "mt_raw": N_FEATURES, "mt_l2": N_FEATURES}
    arrays = {}
    for name, dim in dimensions.items():
        path = directory / f"{name}_per_texture.npy"
        shape = (n_textures, len(base.plotting.STIM), dim)
        arrays[name] = np.load(path, mmap_mode="r+") if path.exists() else np.lib.format.open_memmap(
            path, mode="w+", dtype=float, shape=shape)
        assert arrays[name].shape == shape
    progress = directory / "evaluation_progress.json"
    completed = json.loads(progress.read_text())["completed_textures"] if progress.exists() else 0
    for texture in range(completed, n_textures):
        for index, (azimuth, elevation) in enumerate(base.plotting.STIM):
            movie = matched.centered_movie(azimuth, elevation, seed=90000+texture, config=config)
            stages = model.transform(movie, return_stages=True)
            v1 = stages["v1_complex"].mean(axis=2)
            pos = model.positions+(v1.shape[0]-config.size)//2
            v1 = v1[pos][:, pos].ravel()
            mt_raw = stages["mt_pattern"].mean(axis=2).ravel()
            arrays["v1"][texture, index] = v1
            arrays["mt_raw"][texture, index] = mt_raw
            arrays["mt_l2"][texture, index] = mt_raw/(np.linalg.norm(mt_raw)+1e-12)
            if texture == 0 and azimuth == 90 and elevation == 0:
                np.savez_compressed(directory / "example_forward_stages.npz", movie=movie,
                    v1=v1, mt_raw=mt_raw, mt_l2=arrays["mt_l2"][texture, index],
                    mt_pattern=stages["mt_pattern"], times_s=(np.arange(config.frames)-(config.frames-1)/2)/config.fps)
        for array in arrays.values():
            array.flush()
        atomic_json(progress, dict(completed_textures=texture+1))
        print(f"Speed-matched evaluation: scene {texture+1}/{n_textures}", flush=True)
    for array in arrays.values():
        assert np.isfinite(array).all() and np.min(array) >= 0
    np.testing.assert_allclose(np.linalg.norm(arrays["mt_l2"], axis=2), 1, atol=1e-10)
    means = {name: array.mean(axis=0) for name, array in arrays.items()}
    np.savez_compressed(directory / "evaluation_means.npz", **means, stimulus_grid=base.plotting.STIM)
    # Kept separate from the original bank so generic audits can inspect standard keys.
    np.savez_compressed(directory / "evaluation_mt.npz", X=means["mt_l2"],
                         per_texture_X=arrays["mt_l2"], stimulus_grid=base.plotting.STIM)
    power = np.mean(np.sum(arrays["mt_raw"].reshape(n_textures, 120, 225, 25)**2, axis=2), axis=(0, 1))
    fraction = power/power.sum()
    pd.DataFrame(dict(channel=np.arange(25), squared_response_fraction=fraction)).to_csv(
        directory / "mt_channel_activity_fraction.csv", index=False)
    return means


def train_condition(condition, root, arguments):
    directory = Path(root)
    args = Namespace(**arguments)
    config = sh.MovieConfig()
    model = make_model()
    stimuli = pd.read_csv(SOURCE / condition / "training_stimuli.csv").iloc[:args.samples]
    target = directory / condition
    target.mkdir(exist_ok=True)
    stimuli.to_csv(target / "training_stimuli.csv", index=False)
    complete = target / "training_complete.json"
    if not complete.exists():
        path = target / "training_mt.npy"
        progress = target / "training_progress.json"
        if path.exists() and not progress.exists():
            raise ValueError("Partial training features lack a checkpoint")
        features = np.load(path, mmap_mode="r+") if path.exists() else np.lib.format.open_memmap(
            path, mode="w+", dtype=float, shape=(args.samples, N_FEATURES))
        start_row = json.loads(progress.read_text())["next_row"] if progress.exists() else 0
        for i in range(start_row, len(stimuli)):
            row = stimuli.iloc[i]
            movie = matched.centered_movie(row.azimuth_deg, row.elevation_deg, row.speed,
                [row.rotation_x, row.rotation_y, row.rotation_z], seed=int(row.texture_seed), config=config)
            features[i] = sh.mt_feature_vector(model, movie)
            if (i+1) % 100 == 0 or i+1 == len(stimuli):
                features.flush()
                atomic_json(progress, dict(next_row=i+1))
                print(f"{condition}: centered speed-matched features {i+1}/{args.samples}", flush=True)
        assert np.isfinite(features).all() and np.min(features) >= 0
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-10)
        atomic_json(complete, dict(shape=list(features.shape), time_centered=True,
            scene_parameters_read_from=str(SOURCE / condition / "training_stimuli.csv")))
    with np.load(directory / "evaluation_means.npz") as z:
        evaluation = z["mt_l2"]
    response, logs = base.train(model, config, condition, directory, evaluation, args, stimuli=stimuli)
    base.summaries(response, target)
    return condition, logs


def audit(directory, args):
    rows = []
    with np.load(directory / "evaluation_means.npz") as z:
        evaluation = z["mt_l2"]
    model = make_model()
    for condition, _, _ in base.plotting.SPECS:
        root = directory / condition
        features = np.load(root / "training_mt.npy", mmap_mode="r")
        stimuli = pd.read_csv(root / "training_stimuli.csv")
        for i in [0, args.samples//2, args.samples-1]:
            row = stimuli.iloc[i]
            movie = matched.centered_movie(row.azimuth_deg, row.elevation_deg, row.speed,
                [row.rotation_x, row.rotation_y, row.rotation_z], int(row.texture_seed))
            np.testing.assert_allclose(sh.mt_feature_vector(model, movie), features[i], atol=2e-13, rtol=1e-12)
        for index in range(1, args.runs+1):
            with np.load(root / f"nmf_run_{index:02d}.npz") as z:
                weights, coefficients, response = z["W"], z["coefficients"], z["response"]
                metadata = json.loads(str(z["metadata"]))
            np.testing.assert_allclose(response, sh.mix_channels(evaluation, weights), rtol=0, atol=0)
            squared = 0.
            for start in range(0, len(features), 256):
                residual = np.einsum("nk,kd->nd", coefficients[start:start+256], weights,
                                     optimize=False)-features[start:start+256]
                squared += float(np.einsum("ij,ij->", residual, residual, optimize=False))
            error = float(np.sqrt(squared))
            np.testing.assert_allclose(error, metadata["reconstruction_error"], rtol=1e-6, atol=1e-8)
            rows.append(dict(population=condition, run=index, iterations=metadata["iterations"],
                independent_reconstruction_error=error, relative_error=error/np.sqrt(len(features)),
                iteration_capped=metadata["iterations"] == args.max_iter, all_checks_passed=True))
            print(f"Audited {condition} fit {index}/{args.runs}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(directory / "independent_fit_audit.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--runs", type=int, default=14)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--eval-textures", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.samples <= 6000 or min(args.runs, args.max_iter, args.eval_textures, args.workers) < 1:
        raise ValueError("Invalid sample/training/evaluation counts")
    args.out.mkdir(parents=True, exist_ok=True)
    training_args = dict(samples=args.samples, runs=args.runs, components=64, max_iter=args.max_iter,
        eval_textures=args.eval_textures, seed=20261021, rotation_max_rad_s=.1, save_training_movies=False)
    config = dict(movie_config=asdict(sh.MovieConfig()), training=training_args,
        front_end="Released SH filters/steering; new MT velocity bank and matched V1/MT calibration",
        nominal_speeds_px_frame=[.25, .5, 1.], directions_deg=list(range(0, 360, 45)),
        v1_channels=28, mt_channels=25, retained_retinal_sites=225, feature_count=N_FEATURES,
        reference_speed_px_frame=.25, local_divisive_normalization=True, global_pre_nmf_l2=True,
        train_and_evaluation_time_centered=True, evaluation_rotation_zero=True,
        source_scene_parameters=str(SOURCE), original_frontend_sha256=base.digest(Path(sh.__file__)),
        calibrated_frontend_sha256=base.digest(Path(matched.__file__)),
        speed_selection="Measured retinal motion plus fixed-grating direction-selectivity criterion, not MST preferred density; rejected 0.0625 bank",
        spatial_coverage="Same 90-degree center coverage with gray surround; boundary-support caveat retained")
    config = json.loads(json.dumps(config))
    path = args.out / "configuration.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Configuration differs from cached speed-matched run")
    atomic_json(path, config)
    model = make_model()
    atomic_json(args.out / "calibration.json", model.original.calibration)
    validate_frontend(model, args.out)
    if args.validate_only:
        print("Validation passed:", args.out, flush=True)
        return
    means = evaluate(model, sh.MovieConfig(), args.out, args.eval_textures)
    jobs = [condition for condition, _, _ in base.plotting.SPECS]
    if args.workers == 1:
        for condition in jobs:
            train_condition(condition, str(args.out), training_args)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = [pool.submit(train_condition, condition, str(args.out), training_args) for condition in jobs]
            for future in futures:
                future.result()
    checked = audit(args.out, args)
    from plot_speed_matched_movie_full_results import main as draw
    draw(args.out)
    atomic_json(args.out / "validation.json", dict(all_checks_passed=True,
        n_saved_fits=len(checked), n_iteration_capped=int(checked.iteration_capped.sum()),
        training_scene_regeneration_checked=True, projection_and_reconstruction_checked=True,
        driver_sha256=base.digest(Path(__file__))))
    print("Completed calibrated training and figures:", args.out, flush=True)


if __name__ == "__main__":
    main()
