# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Hoberman sphere simulation example
#
# The following runs were used to create the results for the paper:
# > python .\example_sim_hoberman_sphere_newton.py --solver xpbd
# > python .\example_sim_hoberman_sphere_newton.py --solver mujoco
# > python .\example_sim_hoberman_sphere_newton.py --solver kamino
#
###########################################################################

import argparse
import os
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.solvers.kamino._src.utils import logger as msg
from newton._src.solvers.kamino._src.utils.viewer import (
    Color3,
    MeshColors,
    ViewerConfig,
)

try:
    from newton._src.solvers.kamino.benchmark import logging, metrics

    HAS_METRICS = True
except ImportError:
    HAS_METRICS = False

try:
    from newton._src.viewer.recording import LiveMp4Recorder  # noqa: F401

    HAS_RECORDING = True
except ImportError:
    HAS_RECORDING = False

from mujoco_warp._src import types  # noqa: TID253

wp.set_module_options({"enable_backward": False})

EXPORT_MODEL_NAME = "hoberman_sphere"

KAMINO_ASSETS_DISNEY_PATH = (
    Path("D:/gmaloisel/Documents/Quick access shortcuts/Kamino - Data/kamino-assets-disney/")
    # Path(os.path.dirname(__file__)) / ".." / ".." / "kamino-assets-disney"
)


def get_asset_path(model_name: str, model_filename: str) -> str | None:
    current_dir = Path(os.path.dirname(__file__))
    # Check local folder
    local_model_dir = current_dir / "models" / model_name
    local_model_path = local_model_dir / model_filename
    if local_model_path.exists():
        return str(local_model_path)

    # Check asset repo folder
    asset_model_dir = KAMINO_ASSETS_DISNEY_PATH / "usda" / model_name
    asset_model_path = asset_model_dir / model_filename
    if asset_model_path.exists():
        return str(asset_model_path)

    return None


class Example:
    def __init__(self, viewer, args):

        solver = getattr(args, "solver", "kamino")
        msg.info(f"Using solver = {solver}")

        # Set simulation run-time configurations
        self.fps = 50
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = args.sim_substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.sim_frame = 0

        msg.info(f"Using sim_dt = {self.sim_dt} ({self.sim_substeps} substeps per frame)")

        self.world_count = args.world_count

        self.viewer = viewer
        self.record_video = HAS_RECORDING and args.record_video and isinstance(self.viewer, newton.viewer.ViewerGL)
        self.max_frame = args.num_frames if HAS_RECORDING and args.record_video is not None else -1

        self.video_path = None
        if self.record_video:
            if args.video_path is not None:
                self.video_path = Path(args.video_path)
            else:
                self.video_path = (
                    Path(os.path.dirname(__file__))
                    / "videos"
                    / EXPORT_MODEL_NAME
                    / f"{EXPORT_MODEL_NAME}_{args.solver}.mp4"
                )

        self.show_mujoco_viewer = solver == "mujoco" and args.mujoco_viewer
        self.mujoco_debug_output = solver == "mujoco" and args.mujoco_debug_output
        self.record_metrics = HAS_METRICS and args.record_metrics

        # Load the USD and add it to the builder
        model_name = "hoberman_sphere"
        model_path = get_asset_path(model_name, f"{model_name}_articulation.usda")

        # Create a single-robot model builder and register the solver-specific custom attributes
        msg.notif("Creating and configuring the model builder...")
        robot_builder = newton.ModelBuilder()
        if solver == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(robot_builder)
        elif solver == "xpbd":
            newton.solvers.SolverXPBD.register_custom_attributes(robot_builder)
        elif solver == "vbd":
            newton.solvers.SolverVBD.register_custom_attributes(robot_builder)
        elif solver == "mujoco":
            newton.solvers.SolverMuJoCo.register_custom_attributes(robot_builder)

        # Load the basic four-bar USD and add it to the builder
        msg.notif("Loading USD asset and adding it to the model builder...")
        robot_builder.begin_world()
        robot_builder.add_usd(
            model_path,
            force_show_colliders=True,
            force_position_velocity_actuation=True,
            enable_self_collisions=False,
            hide_collision_shapes=True,
            collapse_fixed_joints=False,
        )

        # robot_builder.add_ground_plane(height=-2.0)
        robot_builder.end_world()

        # Create the model from the builder
        msg.notif("Creating the model from the builder...")
        robot_builder.color()
        self.model = robot_builder.finalize(skip_validation_joints=True)

        self.model.set_gravity([0.0, 0.0, 0.0])

        # Set initial velocities
        lin_vel_global = np.array([0.0, 0.0, 0.0])
        ang_vel_global = np.array([0.0, 0.0, 1.0]) * 0.5
        body_q_np = self.model.body_q.numpy()
        body_qd = []
        for body_id in range(self.model.body_count):
            lin_vel = lin_vel_global + np.cross(ang_vel_global, body_q_np[body_id, 0:3])
            body_qd.append(np.concatenate((lin_vel, ang_vel_global)))
        self.model.body_qd.assign(body_qd)

        # Create the solver for the given model
        if solver == "kamino":
            # Create and configure settings for SolverKamino and the collision detector
            solver_config = newton.solvers.SolverKamino.Config.from_model(self.model)
            solver_config.sparse_dynamics = True  # Necessary option
            solver_config.sparse_jacobian = True
            solver_config.use_collision_detector = False
            solver_config.collision_detector.pipeline = "unified"
            solver_config.collision_detector.max_contacts = 1
            solver_config.collision_detector.max_contacts_per_pair = 1
            solver_config.collision_detector.max_contacts_per_world = 1
            solver_config.collision_detector.max_triangle_pairs = 1
            solver_config.dynamics.preconditioning = True
            solver_config.dynamics.linear_solver_type = "CR"
            solver_config.dynamics.linear_solver_kwargs = {"maxiter": 9}
            solver_config.constraints.alpha = 0.01
            solver_config.padmm.primal_tolerance = 1e-4
            solver_config.padmm.dual_tolerance = 1e-4
            solver_config.padmm.compl_tolerance = 1e-4
            solver_config.padmm.max_iterations = 50 if args.iterations is None else args.iterations
            # solver_config.padmm.rho_0 = 0.02
            solver_config.padmm.rho_0 = 0.001
            solver_config.padmm.eta = 1e-5
            solver_config.padmm.use_acceleration = True
            solver_config.padmm.warmstart_mode = "containers"
            solver_config.padmm.contact_warmstart_method = "geom_pair_net_force"
            solver_config.padmm.penalty_update_method = "fixed"
            solver_config.integrator = "euler"

            self.solver = newton.solvers.SolverKamino(model=self.model, config=solver_config)
        elif solver == "xpbd":
            self.solver = newton.solvers.SolverXPBD(
                model=self.model,
                iterations=10 if args.iterations is None else args.iterations,
                joint_angular_relaxation=0.1,
            )
        elif solver == "vbd":
            self.solver = newton.solvers.SolverVBD(
                model=self.model,
                iterations=10 if args.iterations is None else args.iterations,
                rigid_avbd_alpha=1.0,
            )
        elif solver == "mujoco":
            if args.passive_damping > 0.0:
                passive_damping = self.model.mujoco.dof_passive_damping.numpy()
                n_dof_per_world = passive_damping.size // self.world_count
                # Skip the first 6 DOFs per world (floating-base FREE joint); damping
                # those would mean drag against the world.
                passive_damping.reshape(self.world_count, n_dof_per_world)[:, 6:] = args.passive_damping
                self.model.mujoco.dof_passive_damping.assign(passive_damping)

            self.solver = newton.solvers.SolverMuJoCo(
                model=self.model,
                use_mujoco_cpu=False,
                solver="newton",
                integrator="implicitfast",
                cone="elliptic",
                iterations=100 if args.iterations is None else args.iterations,
                ls_iterations=50,
                use_mujoco_contacts=True,
                disable_contacts=True,
                jacobian="sparse",
            )

            # Loop-closure equalities: (timeconst, dampratio) solref with stiff solimp.
            # timeconst must exceed 2*sim_dt (MuJoCo refsafe)
            eq_solref = self.solver.mjw_model.eq_solref.numpy()
            eq_solimp = self.solver.mjw_model.eq_solimp.numpy()
            # solref default: [0.02, 1.0]
            eq_solref[0, :, :] = np.array([0.02, 1.0], dtype=np.float32)[None, :]
            # solimp default: [0.9, 0.95, 0.001, 0.5, 2.0]
            eq_solimp[0, :, :] = np.array([0.9, 0.95, 0.001, 0.5, 2.0], dtype=np.float32)[None, :]
            self.solver.mjw_model.eq_solref.assign(eq_solref)
            self.solver.mjw_model.eq_solimp.assign(eq_solimp)

        # Create state, control, and contacts data containers
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = None

        # Updating joint velocities from body velocities (required for MuJoCo)
        newton.eval_ik(
            model=self.model,
            state=self.state_0,
            joint_q=self.state_0.joint_q,
            joint_qd=self.state_0.joint_qd,
        )

        # Attach the model to the viewer for visualization
        self.viewer.set_model(self.model)

        self.metrics_container = None
        self.metrics_logger = None
        if self.record_metrics:
            self.metrics_container = metrics.PhysicsMetrics(model=self.model)
            self.metrics_logger = logging.PhysicsMetricsLogger(
                metrics=self.metrics_container,
                max_frames=1000,
                mode=logging.PhysicsMetricsLogger.Mode.BOUNDED,
                decimation=1,
                dt=self.sim_dt,
            )

        # Capture the simulation graph if running on CUDA
        # NOTE: This only has an effect on GPU devices
        self.capture()

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    # simulate() performs one frame's worth of updates
    def simulate(self):
        for i in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)

            if self.contacts is not None:
                self.collision_pipeline.collide(self.state_0, self.contacts)

            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            if self.sim_substeps % 2 == 1 and i == self.sim_substeps - 1:
                # Swap states by copying the state arrays for graph capture
                self.state_0.assign(self.state_1)
            else:
                # We can just swap the state references
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        # If we're recording video and the recording has not started yet, we
        # skip this simulation step
        if self.sim_frame == 0 and self.record_video and not self.viewer._recorder.is_recording:
            return

        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt
        self.sim_frame += 1

        if self.record_metrics:
            # Joint constraint metrics
            metrics.compute_joint_constraint_metrics(
                self.model,
                self.state_0,
                self.state_1,
                self.metrics_container,
            )
            metrics.compute_per_world_joint_constraint_summary(
                self.model,
                self.metrics_container,
            )

            if self.contacts is not None:
                # Contact constraint metrics
                metrics.compute_contact_constraint_metrics(
                    self.model,
                    self.state_0,
                    self.state_1,
                    self.contacts,
                    self.metrics_container,
                    self.sim_dt,
                )
                metrics.compute_per_world_contact_constraint_summary(
                    self.model,
                    self.contacts,
                    self.metrics_container,
                )

            self.metrics_logger.log()

        if self.show_mujoco_viewer:
            self.solver.render_mujoco_viewer()

        if self.mujoco_debug_output:
            data = self.solver.mjw_data
            w = 0
            nefc = int(data.nefc.numpy()[w])

            type = data.efc.type.numpy()[w, :nefc]
            eid = data.efc.id.numpy()[w, :nefc]

            eqid = None
            if eqid is not None:
                rows = np.flatnonzero((type == int(types.ConstraintType.EQUALITY)) & (eid == eqid))
            else:
                rows = np.flatnonzero(type == int(types.ConstraintType.EQUALITY))

            force = data.efc.force.numpy()[w, rows]
            D = data.efc.D.numpy()[w, rows]

            pos = data.efc.pos.numpy()[w, rows]
            vel = data.efc.vel.numpy()[w, rows]

            residual = -force / D
            # cost = 0.5 * D * residual**2

            print("max abs pos:", np.max(np.abs(pos)))
            print("max abs vel:", np.max(np.abs(vel)))
            print("max abs residual:", np.max(np.abs(residual)))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        # Since rendering is called after stepping the simulation, the previous and next
        # states correspond to self.state_1 and self.state_0 due to the reference swaps,
        # so contacts are rendered with self.state_1 to match the body positions at the
        # time of contact generation.
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_1)
        self.viewer.end_frame()

        if self.record_video:
            if self.sim_frame == 0 and not self.viewer._recorder.is_recording:
                # Start recording if not already started
                self.video_path.parent.mkdir(parents=True, exist_ok=True)
                self.viewer._recorder.set_quality(80.0)
                self.viewer._record_sim_fps = self.fps
                self.viewer._use_simulation_record_fps()
                self.viewer._start_recording(str(self.video_path))
            elif self.sim_frame > self.max_frame:
                # Pause viewer after maximum number of frames
                self.viewer._stop_recording()
                self.viewer.close()

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        parser.add_argument(
            "--passive-damping",
            type=float,
            default=0.0,
            help="Passive joint damping (N.m.s/rad) applied to every non-base DOF (MuJoCo).",
        )
        parser.add_argument(
            "--sim-substeps",
            type=int,
            default=10,
            help="Inner solver steps per visualization frame (100 Hz frame / substeps).",
        )
        parser.add_argument(
            "--iterations",
            type=int,
            default=None,
            help="Number of iterations used in the solver. Defaults to None, in which case a solver-specific default will be used.",
        )
        parser.add_argument(
            "--solver",
            type=str,
            default="kamino",
            choices=("kamino", "xpbd", "vbd", "mujoco"),
            help="Solver backend to use.",
        )
        parser.add_argument(
            "--mujoco-viewer",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Additionally show the MuJoCo viewer when simulating with MuJoCo",
        )
        parser.add_argument(
            "--mujoco-debug-output",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Outputs debug information for MuJoCo",
        )
        if HAS_METRICS:
            parser.add_argument(
                "--record-metrics",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="Records physics metrics",
            )
        if HAS_RECORDING:
            parser.add_argument(
                "--record-video",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="Records a video of the animation. If enabled, the viewer will run for `num-frames` frames, recording video, and then close.",
            )
            parser.add_argument(
                "--video-path",
                type=str,
                default=None,
                help="Output path for the video file.",
            )
        return parser


def apply_render_config(example: Example, cfg: ViewerConfig, exposure: float | None = None):
    """Apply render configuration to the viewer."""
    viewer = example.viewer
    renderer = viewer.renderer
    model = example.model

    def apply_shape_colors(shape_colors: dict[int, Color3]):
        for shape_idx, color in shape_colors.items():
            model.shape_color[shape_idx : shape_idx + 1].fill_(wp.vec3(color))

    # Shape colors (robot only)
    if cfg.robot_color is not None:
        shape_body = model.shape_body.numpy()
        color_overrides: dict[int, Color3] = {}
        for s in range(model.shape_count):
            if int(shape_body[s]) >= 0:
                color_overrides[s] = cfg.robot_color
        if color_overrides:
            apply_shape_colors(color_overrides)

    # Lighting settings
    if cfg.diffuse_scale is not None:
        renderer.diffuse_scale = cfg.diffuse_scale
    if cfg.specular_scale is not None:
        renderer.specular_scale = cfg.specular_scale
    if cfg.shadow_radius is not None:
        renderer.shadow_radius = cfg.shadow_radius
    if cfg.shadow_extents is not None:
        renderer.shadow_extents = cfg.shadow_extents
    if cfg.spotlight_enabled is not None:
        renderer.spotlight_enabled = cfg.spotlight_enabled

    if exposure is not None:
        renderer.exposure = exposure

    # Sky color (renderer.sky_upper = "Sky Color" in viewer GUI)
    if cfg.sky_color is not None:
        renderer.sky_upper = cfg.sky_color

    # Directional light color
    if cfg.light_color is not None:
        renderer._light_color = cfg.light_color

    # Background brightness — scales ground color (renderer.sky_lower) and ground plane shapes
    if cfg.background_brightness_scale is not None:
        s = cfg.background_brightness_scale
        renderer.sky_lower = tuple(min(c * s, 1.0) for c in renderer.sky_lower)
        # Also brighten ground plane shape colors
        shape_body = model.shape_body.numpy()
        shape_colors = model.shape_color.numpy()
        ground_colors: dict[int, Color3] = {}
        for s_idx in range(model.shape_count):
            if int(shape_body[s_idx]) < 0:
                cur = shape_colors[s_idx]
                ground_colors[s_idx] = tuple(min(float(c) * s, 1.0) for c in cur)
        if ground_colors:
            apply_shape_colors(ground_colors)


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)

    # Force CPU encoding
    if HAS_RECORDING and args.record_video:
        viewer._recorder._pick_encoder = lambda exe: "libx264"

    example = Example(viewer, args)

    apply_render_config(
        example,
        ViewerConfig(
            robot_color=MeshColors.YELLOW,
            diffuse_scale=0.6,
            specular_scale=0.2,
            spotlight_enabled=False,
            background_brightness_scale=2.0,
            sky_color=(1.0, 1.0, 1.0),
            shadow_radius=10.0,
        ),
        exposure=1.2,
    )

    # If only a single-world is created, set initial camera position for better
    # view of the system.
    if args.world_count == 1 and hasattr(example.viewer, "set_camera"):
        camera_pos = wp.vec3(10.0, 0.0, 2.0)
        pitch = -12.2
        yaw = -177.8
        example.viewer.set_camera(camera_pos, pitch, yaw)

    if HAS_RECORDING and not args.record_video:
        example.viewer._paused = True

    msg.notif("Starting the simulation...")
    newton.examples.run(example, args)

    if HAS_METRICS and args.record_metrics:
        metrics = example.metrics_logger.to_numpy()
        print(
            np.mean(metrics["joints_r_cts_penetration"]),
            np.max(metrics["joints_r_cts_penetration"]),
        )
        print(
            np.mean(metrics["joints_r_cts_velocity"]),
            np.max(metrics["joints_r_cts_velocity"]),
        )
