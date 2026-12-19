"""Reconstruct synchronized HW4 windows from a metric trajectory seed and static visual matches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import hw4

# Initialization only. Camera-to-vehicle yaw, downward pitch, roll (degrees), camera centre
# (right, down, forward in metres from the rear axle), f / image width and radial fisheye terms.
# These are approximate fits to the public synchronized HW4 sample, not factory parameters.
START = {
    "front": (0, 0, 0, (0, -1.43, 2.2), 1.25, -0.15, 0.30),
    "back": (181, 33.8, -2.3, (0, -0.98, -0.92), 0.329, -0.006, -0.005),
    "left_pillar": (-71, 3.4, -0.1, (-0.89, -1.15, 1.25), 0.715, -0.069, -0.022),
    "right_pillar": (69, 5.7, 1.1, (0.89, -1.15, 1.25), 0.712, -0.065, -0.024),
    "left_repeater": (-142, 1, -3, (-0.95, -0.85, 2.68), 0.71, -0.05, -0.036),
    "right_repeater": (140, 3.8, -0.7, (0.95, -0.85, 2.68), 0.719, -0.06, -0.034),
}


def initialize_lens(c, name: str, fixed=None) -> None:
    if fixed:
        lens = fixed[name]
        w, h = lens["size"]
        if lens["model"] != "RADIAL_FISHEYE" or abs(c.width / w - c.height / h) > 0.003:
            raise SystemExit(f"{name} must have the same aspect ratio and lens model as the reference")
        f, cx, cy, k1, k2 = lens["params"]
        c.params = np.array([f * c.width / w, cx * c.width / w, cy * c.height / h, k1, k2])
        c.has_prior_focal_length = True
        return
    f, k1, k2 = START[name][-3:]
    cx, cy = (0.507, 0.506) if name == "back" else (0.5, 0.5)
    c.params = np.array([f * c.width, cx * c.width, cy * c.height, k1, k2])
    c.has_prior_focal_length = True


def features(pc, work: Path, threads: int, fixed=None) -> None:
    db = work / "colmap.db"
    if db.exists():
        raise SystemExit(f"{db} already exists. Use --reuse-matches or prepare a fresh run.")
    pc.extract_features(
        db,
        work / "images",
        camera_mode=pc.CameraMode.PER_FOLDER,
        device=pc.Device.cpu,
        reader_options=pc.ImageReaderOptions(
            camera_model="RADIAL_FISHEYE", mask_path=work / "masks", default_focal_length_factor=0.65
        ),
        extraction_options=pc.FeatureExtractionOptions(num_threads=threads),
    )
    with pc.Database.open(db) as con:
        pc.apply_rig_config(pc.read_rig_config(work / "rig_config.json"), con)
        names = {im.camera_id: im.name.split("/")[0] for im in con.read_all_images()}
        for c in con.read_all_cameras():
            initialize_lens(c, names[c.camera_id], fixed)
            con.update_camera(c)
    pc.match_image_pairs(
        db,
        matching_options=pc.FeatureMatchingOptions(num_threads=threads),
        pairing_options=pc.ImportedPairingOptions(match_list_path=work / "pairs.txt"),
        device=pc.Device.cpu,
    )
    (work / "matched.json").write_text(json.dumps({"pycolmap": pc.__version__}))


def camera_to_vehicle(name: str) -> tuple[np.ndarray, np.ndarray]:
    yaw, pitch, roll, xyz, *_ = START[name]
    return Rotation.from_euler("YXZ", [yaw, -pitch, roll], degrees=True).as_matrix(), np.array(xyz)


def seed(pc, db: Path, clock: dict, fixed=None):
    """Build a COLMAP rig whose reference sensor is the front camera. Pose convention
    is world-to-camera in OpenCV axes. Clock positions refer to the rear axle."""
    samples = clock["frames"][:: clock["step"]]
    result = pc.Reconstruction()
    with pc.Database.open(db) as con:
        rigs, frames, images, cameras = (
            con.read_all_rigs(),
            con.read_all_frames(),
            con.read_all_images(),
            con.read_all_cameras(),
        )
    if len(rigs) != 1 or len(frames) != len(samples):
        raise SystemExit("rig and frame count must match the synchronized exposures")
    rig = rigs[0]
    names = {im.camera_id: im.name.split("/")[0] for im in images}
    indices = {im.image_id: int(Path(im.name).stem) for im in images}
    if set(names.values()) != set(START) or names[rig.ref_sensor_id.id] != "front":
        raise SystemExit("expected all six views with the front camera as reference")
    front, origin = camera_to_vehicle("front")
    for cam in cameras:
        if cam.sensor_id == rig.ref_sensor_id:
            continue
        name = names[cam.camera_id]
        if fixed:
            orient = front @ np.array(fixed[name]["camera_to_front"])
            xyz = origin + front @ np.array(fixed[name]["centre_relative_to_front_m"])
        else:
            orient, xyz = camera_to_vehicle(name)
        rel = pc.Rigid3d(pc.Rotation3d(orient.T @ front), orient.T @ (origin - xyz))
        rig.set_sensor_from_rig(cam.sensor_id, rel)
    for cam in cameras:
        initialize_lens(cam, names[cam.camera_id], fixed)
        result.add_camera(cam)
    result.add_rig(rig)
    offset = np.array([samples[0]["x"], 0, samples[0]["z"]])
    for frame in frames:
        idxs = {indices[i.id] for i in frame.image_ids}
        if len(idxs) != 1 or len(frame.image_ids) != len(START):
            raise SystemExit("incomplete or misaligned synchronized frame")
        sample = samples[idxs.pop()]
        pose = Rotation.from_euler("y", sample["yaw"], degrees=True).as_matrix()
        xyz = np.array([sample["x"], 0, sample["z"]]) - offset + pose @ origin
        rotation = (pose @ front).T
        frame.rig_from_world = pc.Rigid3d(pc.Rotation3d(rotation), -rotation @ xyz)
        result.add_frame(frame)
    for im in images:
        result.add_image(im)
    for frame in frames:
        result.register_frame(frame.frame_id)
    return result


def refine(
    pc,
    model,
    prior,
    threads: int,
    loss: float,
    sigma: float,
    *,
    fixed_sensors: bool,
    principal: bool,
    fixed_lens: bool = False,
):
    """Use a soft planar trajectory constraint to limit scale drift in a forward drive.
    Vertical motion is less certain (slopes, suspension), so reserve it more freedom.
    Sigma is a tuning weight, not measured sensor accuracy."""

    opts = pc.BundleAdjustmentOptions()
    opts.refine_sensor_from_rig = not fixed_sensors
    opts.refine_principal_point = principal
    opts.refine_focal_length = not fixed_lens
    opts.refine_extra_params = not fixed_lens
    opts.ceres.loss_function_type = pc.LossFunctionType.CAUCHY
    opts.ceres.loss_function_scale = loss
    opts.ceres.solver_options.max_num_iterations = 35
    opts.ceres.solver_options.function_tolerance = 1e-5
    opts.ceres.solver_options.num_threads = threads
    config = pc.BundleAdjustmentConfig()
    priors = []
    for k, image in model.images.items():
        config.add_image(k)
        priors.append(
            pc.PosePrior(
                pose_prior_id=k,
                corr_data_id=image.data_id,
                position=prior.image(k).projection_center(),
                position_covariance=np.diag([sigma**2, (sigma * 6) ** 2, sigma**2]),
                coordinate_system=pc.PosePriorCoordinateSystem.CARTESIAN,
            )
        )
    popts = pc.PosePriorBundleAdjustmentOptions()
    popts.alignment_ransac.max_error = 6.0
    adjuster = pc.create_pose_prior_bundle_adjuster(opts, popts, config, priors, model)
    summary = adjuster.solve()
    if not summary.is_solution_usable():
        raise SystemExit("the rig solve diverged. Choose a textured window containing a turn")


def triangulate(pc, work: Path, threads: int, fixed=None):
    db = work / "colmap.db"
    if not db.is_file() or not (work / "matched.json").exists():
        raise SystemExit("missing completed feature matches")
    clock = json.loads((work / hw4.CLOCK).read_text())
    model = seed(pc, db, clock, fixed)
    prior = seed(pc, db, clock, fixed)
    out = work / "sparse" / "0"
    out.mkdir(exist_ok=True, parents=True)
    opt = pc.IncrementalPipelineOptions(num_threads=threads, random_seed=42)
    opt.triangulation.ignore_two_view_tracks = False
    opt.triangulation.create_max_angle_error = 2.2
    opt.triangulation.continue_max_angle_error = 2.2
    opt.mapper.filter_max_reproj_error = 9.0
    opt.ba_global_max_refinements = 1
    opt.ba_refine_sensor_from_rig = False
    if fixed:
        opt.ba_refine_focal_length = False
        opt.ba_refine_principal_point = False
        opt.ba_refine_extra_params = False
    opt.ba_global_max_num_iterations = 10
    model = pc.triangulate_points(model, db, work / "images", out, options=opt)
    print("Initial triangulation", model.summary(), flush=True)
    if model.num_points3D() < 100:
        raise SystemExit("too few static matches triangulated. Use a longer, moving segment with a turn.")
    for i, (loss, thresh, sigma) in enumerate([(3.0, 6.0, 0.12), (2.0, 4.0, 0.08), (1.5, 2.5, 0.045)]):
        refine(
            pc,
            model,
            prior,
            threads,
            loss,
            sigma,
            fixed_sensors=i == 0 or bool(fixed),
            principal=i == 2 and not fixed,
            fixed_lens=bool(fixed),
        )
        om = pc.ObservationManager(model)
        om.filter_all_points3D(thresh, 1.2)
        model.update_point_3d_errors()
        print(model.summary(), flush=True)
        for cam in model.cameras.values():
            print(cam, flush=True)
        model.write(out)
    return model


def diagnostics(model, clock: dict) -> dict:
    """A seeded frame is not proof of registration. Count actual image support and check the turn."""
    by_cam = {}
    fronts = []
    for im in model.images.values():
        if not im.has_pose:
            continue
        name, file = im.name.split("/")
        by_cam.setdefault(name, []).append(im.num_points3D)
        if name == "front":
            fronts.append((int(Path(file).stem), im))
    fronts.sort()
    if len(fronts) < 3:
        raise SystemExit("too few front poses for a trajectory")
    imu = clock["frames"][:: clock["step"]]
    rotations = np.array([im.cam_from_world().rotation.matrix() for _, im in fronts])
    pts = np.array([im.projection_center() for _, im in fronts])
    forward = rotations[:, 2]
    up = -rotations[:, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    right = np.cross(forward[0], up)
    right /= np.linalg.norm(right)
    delta = np.unwrap(np.arctan2(forward @ right, forward @ np.cross(up, right)))
    reference = np.unwrap(np.deg2rad([imu[i]["yaw"] for i, _ in fronts]))
    err = np.rad2deg((delta - delta[0]) - (reference - reference[0]))
    speed_path = np.array([[imu[i]["x"], imu[i]["z"]] for i, _ in fronts])
    distance = np.linalg.norm(np.diff(speed_path, axis=0), axis=1).sum()
    length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    mpu = float(distance / max(length, 1e-8))
    by_name = {}
    ref = fronts[0][1]
    ref_rot = ref.cam_from_world().rotation.matrix()
    for im in model.images.values():
        if im.frame_id != ref.frame_id:
            continue
        name = im.name.split("/")[0]
        c = im.camera
        relative = ref_rot @ im.cam_from_world().rotation.matrix().T
        yaw, neg_pitch, roll = Rotation.from_matrix(relative).as_euler("YXZ", degrees=True)
        pos = ref_rot @ (im.projection_center() - ref.projection_center()) * mpu
        support = np.array(by_cam[name])
        by_name[name] = {
            "size": [c.width, c.height],
            "model": c.model_name,
            "params": c.params.tolist(),
            "centre_relative_to_front_m": pos.tolist(),
            "camera_to_front": relative.tolist(),
            "yaw_deg": float(yaw),
            "pitch_down_deg": float(-neg_pitch),
            "roll_deg": float(roll),
            "images": len(support),
            "supported_images": int((support >= 15).sum()),
            "median_tracks": float(np.median(support)),
        }
    return {
        "note": "Estimated from image tracks and a telemetry seed. Support means at least 15 matched landmarks.",
        "cameras": by_name,
        "seeded_frames": len(imu),
        "front_poses": len(fronts),
        "points": model.num_points3D(),
        "observations": model.compute_num_observations(),
        "mean_reprojection_px": model.compute_mean_reprojection_error(),
        "estimated_metres_per_unit": mpu,
        "speed_distance_m": float(distance),
        "turn_deg": float(np.rad2deg(delta[-1] - delta[0])),
        "reference_turn_deg": float(np.rad2deg(reference[-1] - reference[0])),
        "yaw_rmse_deg": float(np.sqrt(np.mean(err**2))),
    }


def solve(work: Path, threads: int, reuse: bool, sparse_only: bool, reference: Path | None = None) -> None:
    import time

    from . import recon

    if not (work / hw4.CLOCK).is_file():
        raise SystemExit("use import-hw4 and prep to select a contiguous, synchronized window first")
    if threads < 1:
        raise SystemExit("--threads must be positive")
    try:
        import pycolmap as pc
    except ImportError as e:
        raise SystemExit("calibrate requires the rig extra (uv sync --extra rig)") from e
    fixed = None
    if reference:
        fixed = json.loads(reference.read_text()).get("cameras")
        if not fixed or set(fixed) != set(START):
            raise SystemExit("use a complete six-camera calibration.json from the same drive")
    t0 = time.perf_counter()
    if not reuse:
        if fixed:
            from . import prep

            # With known camera transforms, use a smaller matching neighborhood.
            meta = json.loads((work / "meta.json").read_text())
            prep.write_pairs(work, meta["cams"], same_k=2, cross_k=3, fps=meta["fps"])
        features(pc, work, threads, fixed)
    model = triangulate(pc, work, threads, fixed)
    report = diagnostics(model, json.loads((work / hw4.CLOCK).read_text()))
    report["fixedRig"] = bool(fixed)
    (work / "calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    timing = {"sfm": time.perf_counter() - t0}
    print(
        f"{report['points']} landmarks, {report['mean_reprojection_px']:.3f} px mean reprojection error, "
        f"{report['turn_deg']:.2f}° visual turn vs {report['reference_turn_deg']:.2f}° telemetry"
    )
    if not sparse_only:
        t0 = time.perf_counter()
        dense = recon.undistort(work, work / "sparse" / "0", pc)
        recon.snapshot_dense(work)
        recon.export_path(work, dense)
        timing["undistort"] = time.perf_counter() - t0
        print(f"Ready for otrv recon {work.name} --skip-sfm")
    (work / "timings.json").write_text(json.dumps(timing))


if __name__ == "__main__":
    # A separate process lets Ctrl+C interrupt a long native optimization immediately,
    # even if it is unable to run Python signal handlers until the next iteration.
    import signal
    import sys

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    ref = Path(sys.argv[sys.argv.index("--fixed-rig") + 1]) if "--fixed-rig" in sys.argv else None
    solve(Path(sys.argv[1]), int(sys.argv[2]), "--reuse-matches" in sys.argv, "--sparse-only" in sys.argv, ref)
