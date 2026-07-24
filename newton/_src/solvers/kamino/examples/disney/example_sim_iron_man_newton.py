# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Iron Man simulation example
#
# The following runs were used to create the results for the paper:
# > python .\example_sim_iron_man_newton.py --solver xpbd --sim-substeps 50
# > python .\example_sim_iron_man_newton.py --solver xpbd --sim-substeps 10 --iterations 10
# > python .\example_sim_iron_man_newton.py --solver mujoco --sim-substeps 50
# > python .\example_sim_iron_man_newton.py --solver mujoco --sim-substeps 50 --mujoco-solref 0.02 1.0 --mujoco-solimp 0.9 0.95 0.001 0.5 2.0
# > python .\example_sim_iron_man_newton.py --solver kamino --sim-substeps 2
# > python .\example_sim_iron_man_newton.py --solver fk
#
###########################################################################

import argparse
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd  # noqa: TID253

import newton
import newton.examples
from newton._src.solvers.kamino._src.utils import logger as msg
from newton._src.solvers.kamino._src.utils.control import AnimationJointReference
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

HAS_OLD_RESET = not hasattr(newton.solvers.SolverKamino, "ResetConfig")

EXPORT_MODEL_NAME = "iron_man"

KAMINO_ASSETS_DISNEY_PATH = (
    Path("D:/gmaloisel/Documents/Quick access shortcuts/Kamino - Data/kamino-assets-disney/")
    # Path(os.path.dirname(__file__)) / ".." / ".." / "kamino-assets-disney"
)

# Native rate of animation_100fps.npy assets.
ANIMATION_SOURCE_DT = 0.01


@wp.kernel
def _advance_animation_frame(
    time_steps: wp.array[wp.int32],
    animation_length: wp.array[wp.int32],
    animation_loop: wp.int32,
    animation_frame: wp.array[wp.int32],
):
    wid = wp.tid()
    step = time_steps[wid]
    length = animation_length[wid]
    loop = animation_loop

    frame = animation_frame[wid]
    frame += 1
    if loop != 0:
        frame = frame % length
    else:
        if frame >= length:
            frame = length - 1
    animation_frame[wid] = frame

    time_steps[wid] = step + 1


@wp.kernel
def _extract_joint_targets(
    animation_frame: wp.array[wp.int32],
    animation_q_j_ref: wp.array2d[wp.float32],
    animation_indices: wp.array2d[wp.int32],
    joint_target_pos: wp.array[wp.float32],
):
    wid, cid = wp.tid()
    frame = animation_frame[wid]
    dof_index = animation_indices[wid, cid]
    joint_target_pos[dof_index] = animation_q_j_ref[frame, cid]


@dataclass
class AnimationData:
    animation_coord_indices: np.ndarray
    animation_q_j_ref: wp.array
    animation_indices: wp.array
    animation_frame: wp.array
    time_steps: wp.array
    animation_length: wp.array
    animation_loop: int
    num_channels: int
    world_count: int
    animation_dt: float
    animation_host: np.ndarray


def init_animation(
    model: newton.Model,
    animation_path: str,
    animation_joint_paths: list[str],
    *,
    animation_dt: float = ANIMATION_SOURCE_DT,
    target_dt: float | None = None,
    start_frame: int = 0,
    animation_speed: float = 1.0,
    loop: bool = False,
) -> AnimationData:
    anim = np.load(animation_path).astype(np.float32)
    if anim.shape[1] != len(animation_joint_paths):
        raise RuntimeError(f"animation has {anim.shape[1]} channels, expected {len(animation_joint_paths)}")
    anim = anim[start_frame:, :]
    if target_dt is not None and target_dt < animation_dt:
        t0 = start_frame * animation_dt
        anim = AnimationJointReference._upsample_reference_coordinates(
            anim,
            dt_in=animation_dt / animation_speed,
            dt_out=target_dt,
            t0=t0,
            extrapolate=False,
        )
        animation_dt = target_dt

    joint_label = list(model.joint_label)
    joint_qd_start = model.joint_qd_start.numpy()
    joint_q_start = model.joint_q_start.numpy()
    try:
        channel_dofs = np.array(
            [joint_qd_start[joint_label.index(path)] for path in animation_joint_paths],
            dtype=np.int32,
        )
        channel_coords = np.array(
            [joint_q_start[joint_label.index(path)] for path in animation_joint_paths],
            dtype=np.int32,
        )
    except ValueError as e:
        raise RuntimeError(f"animation joint not found in model.joint_label: {e}") from e

    n_dof_per_world = model.joint_dof_count // model.world_count
    world_offsets = np.arange(model.world_count, dtype=np.int32) * n_dof_per_world
    n_q_per_world = model.joint_coord_count // model.world_count
    world_offsets_q = np.arange(model.world_count, dtype=np.int64) * n_q_per_world

    device = model.device
    num_channels = channel_dofs.shape[0]

    with wp.ScopedDevice(device):
        return AnimationData(
            animation_coord_indices=channel_coords[None, :] + world_offsets_q[:, None],
            animation_q_j_ref=wp.array(anim, dtype=wp.float32, device=device),
            animation_indices=wp.array(
                channel_dofs[None, :] + world_offsets[:, None],
                dtype=wp.int32,
                device=device,
            ),
            animation_frame=wp.zeros(model.world_count, dtype=wp.int32, device=device),
            time_steps=wp.zeros(model.world_count, dtype=wp.int32, device=device),
            animation_length=wp.full(model.world_count, anim.shape[0], dtype=wp.int32, device=device),
            animation_loop=1 if loop else 0,
            num_channels=num_channels,
            world_count=model.world_count,
            animation_dt=animation_dt,
            animation_host=anim,
        )


def update_animation_targets(
    animation_data: AnimationData,
    control: newton.Control,
) -> None:
    device = animation_data.animation_q_j_ref.device
    with wp.ScopedDevice(device):
        wp.launch(
            _extract_joint_targets,
            dim=(animation_data.world_count, animation_data.num_channels),
            inputs=[
                animation_data.animation_frame,
                animation_data.animation_q_j_ref,
                animation_data.animation_indices,
                control.joint_target_pos,
            ],
            device=device,
        )
        control.joint_target_vel.zero_()
        wp.launch(
            _advance_animation_frame,
            dim=animation_data.world_count,
            inputs=[
                animation_data.time_steps,
                animation_data.animation_length,
                animation_data.animation_loop,
                animation_data.animation_frame,
            ],
            device=device,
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


# Per-joint PD gains (kp, kd) for the 12 USD-actuated channels.
JOINT_GAINS: dict[str, tuple[float, float]] = {
    "Body_Twist": (5000.0, 700.0),
    "Body_Foresway": (50000.0, 9000.0),
    "Body_Sidesway": (50000.0, 1500.0),
    "Torso_Twist": (600.0, 150.0),
    "Torso_Forebend": (2000.0, 50.0),
    "Head_Nod": (200.0, 5.0),
    "Head_Turn": (50.0, 5.0),
    "Arm_Forward": (700.0, 30.0),
    "Arm_Out": (1000.0, 45.0),
    "Arm_Swing": (400.0, 12.0),
    "Elbow": (300.0, 8.0),
    "Wrist_Twist": (20.0, 10.0),
    "Wrist_Upper": (100.0, 8.0),
    "Wrist_Lower": (50.0, 5.0),
    "Right_Hand_Upper": (20.0, 5.0),
    "Right_Hand_Lower": (50.0, 8.0),
    "Left_Hand_Upper": (10.0, 5.0),
    "Left_Hand_Lower": (50.0, 5.0),
}


def _iter_actuated_dofs(
    builder: newton.ModelBuilder, joint_gains: dict[str, tuple[float, float]]
) -> Iterator[tuple[int, int, float, float]]:
    """Yield (dof_index, coord_index, kp, kd) for actuated builder joints.

      *dof_index* indexes ``joint_qd`` / ``joint_target_pos``; *coord_index*
    indexes ``joint_q``. They differ whenever ``joint_coord_count`` !=
      ``joint_dof_count`` (e.g. floating-base + quaternion joints).
    """
    for joint_i in range(len(builder.joint_type)):
        dof_i = builder.joint_qd_start[joint_i]
        if builder.joint_target_mode[dof_i] == 0:
            continue
        label = builder.joint_label[joint_i]
        for gain_label, gains in joint_gains.items():
            if gain_label in label:
                yield dof_i, builder.joint_q_start[joint_i], gains[0], gains[1]
                break


class Example:
    def __init__(self, viewer, args):

        solver = getattr(args, "solver", "kamino")
        msg.info(f"Using solver = {solver}")

        self.control_mode = args.control_mode
        self.explicit_control = self.control_mode == "explicit"
        self.run_fk = solver == "fk"
        msg.info(f"Using solver = {solver}, control_mode = {self.control_mode}")

        # Set simulation run-time configurations
        self.fps = 100
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = args.sim_substeps if not self.run_fk else 1
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.sim_frame = 0

        msg.info(f"Using sim_dt = {self.sim_dt} ({self.sim_substeps} substeps per frame)")

        self.world_count = args.world_count

        self.kp_scale = args.gain_scale
        self.kd_scale = args.kd_scale if args.kd_scale is not None else self.kp_scale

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

        # Solver notes:
        # - Kamino:
        #   Seems stable with the current setup, independent of the number of
        #   substeps.
        # - MuJoCo:
        #   Needs sim-substeps=50 with the current setup.
        # - XPBD:
        #   Seems stable with the current setup, but perceived actuator stiffness
        #   is highly dependent on time step and number of iterations. With the
        #   default iterations=100, sim-substeps=50 appears to be an appropriate
        #   value.

        if args.shell_model:
            model_name = "iron_man_fixed_hands"
        else:
            model_name = "iron_man_fixed_hands_no_shell"
        model_path = get_asset_path(model_name, f"{model_name}_articulation.usda")

        animation_file = get_asset_path(model_name, "animation_100fps.npy")

        # Get initial pose of the animation to use as initial state for the
        # simulation.
        body_q_init, joint_q_init = self._get_initial_animation_pose(
            model_path,
            animation_file,
        )
        builder = self._create_builder(model_path, solver)

        msg.notif("Creating the model from the builder...")
        self.model = builder.finalize(skip_validation_joints=True)

        # Create the solver for the given model
        if solver == "kamino" or solver == "fk":
            solver_config = newton.solvers.SolverKamino.Config.from_model(self.model)
            # solver_config.collect_solver_info = True
            # solver_config.compute_solution_metrics = True
            # solver_config.sparse_dynamics = True
            solver_config.sparse_jacobian = True
            solver_config.use_collision_detector = False
            solver_config.collision_detector.pipeline = "unified"
            solver_config.collision_detector.max_contacts = 1
            solver_config.collision_detector.max_contacts_per_pair = 1
            solver_config.collision_detector.max_contacts_per_world = 1
            solver_config.collision_detector.max_triangle_pairs = 1
            solver_config.dynamics.preconditioning = True
            solver_config.constraints.alpha = 0.01
            solver_config.padmm.primal_tolerance = 1e-6
            solver_config.padmm.dual_tolerance = 1e-6
            solver_config.padmm.compl_tolerance = 1e-6
            solver_config.padmm.max_iterations = 200 if args.iterations is None else args.iterations
            solver_config.padmm.rho_0 = 0.02
            solver_config.padmm.eta = 1e-5
            solver_config.padmm.use_acceleration = True
            solver_config.padmm.warmstart_mode = "containers"
            solver_config.padmm.contact_warmstart_method = "geom_pair_net_force"
            solver_config.padmm.penalty_update_method = "fixed"
            solver_config.integrator = "euler"
            solver_config.dynamics.linear_solver_type = "LLTBRCM"
            solver_config.dynamics.linear_solver_kwargs = {"maxiter": 9}
            solver_config.use_fk_solver = solver == "fk"
            self.solver = newton.solvers.SolverKamino(model=self.model, config=solver_config)
        elif solver == "xpbd":
            self.solver = newton.solvers.SolverXPBD(
                model=self.model,
                iterations=100 if args.iterations is None else args.iterations,
            )
        elif solver == "vbd":
            self.solver = newton.solvers.SolverVBD(
                model=self.model,
                iterations=100 if args.iterations is None else args.iterations,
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
                impratio=1.0,
                iterations=100 if args.iterations is None else args.iterations,
                ls_iterations=50,
                use_mujoco_contacts=True,
                disable_contacts=True,
            )

            # Loop-closure equalities: (timeconst, dampratio) solref with stiff solimp.
            # timeconst must exceed 2*sim_dt (MuJoCo refsafe)
            eq_solref = self.solver.mjw_model.eq_solref.numpy()
            eq_solimp = self.solver.mjw_model.eq_solimp.numpy()
            # solref default: [0.02, 1.0]
            eq_solref[0, :, :] = np.array(args.mujoco_solref, dtype=np.float32)[None, :]
            # solimp default: [0.9, 0.95, 0.001, 0.5, 2.0]
            eq_solimp[0, :, :] = np.array(args.mujoco_solimp, dtype=np.float32)[None, :]
            self.solver.mjw_model.eq_solref.assign(eq_solref)
            self.solver.mjw_model.eq_solimp.assign(eq_solimp)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = None

        def _apply_pose_to_state(state, body_q, joint_q) -> None:
            state.joint_q.assign(joint_q)
            state.joint_qd.zero_()
            state.body_q.assign(body_q)
            state.body_qd.zero_()

        _apply_pose_to_state(self.state_0, body_q_init, joint_q_init)
        _apply_pose_to_state(self.state_1, body_q_init, joint_q_init)

        self._animation_data: AnimationData | None = None
        stage = Usd.Stage.Open(model_path)
        animation_joint_paths = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            for schema in prim.GetAppliedSchemas()
            if "PhysicsDriveAPI" in schema
        ]
        self._animation_data = init_animation(
            self.model,
            animation_file,
            animation_joint_paths,
            target_dt=self.sim_dt,
        )

        self.actuator_states_0: list = []
        self.actuator_states_1: list = []
        if self.explicit_control:
            for actuator in self.model.actuators:
                self.actuator_states_0.append(actuator.state())
                self.actuator_states_1.append(actuator.state())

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
        self.actuator_position = []
        self.actuator_target_position = []

        # Capture the simulation graph if running on CUDA
        # NOTE: This only has an effect on GPU devices
        self.capture()

    def _create_builder(self, asset_file: str, solver: str):
        robot_builder = newton.ModelBuilder()
        if solver == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(robot_builder)
        elif solver == "xpbd":
            newton.solvers.SolverXPBD.register_custom_attributes(robot_builder)
        elif solver == "vbd":
            newton.solvers.SolverVBD.register_custom_attributes(robot_builder)
        elif solver == "mujoco":
            newton.solvers.SolverMuJoCo.register_custom_attributes(robot_builder)
        robot_builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(
            limit_ke=1.0e3,
            limit_kd=1.0e1,
            friction=1e-5,
            armature=1e-5,
        )
        robot_builder.default_shape_cfg.ke = 2.0e3
        robot_builder.default_shape_cfg.kd = 1.0e2
        robot_builder.default_shape_cfg.kf = 1.0e3
        robot_builder.default_shape_cfg.mu = 0.75
        robot_builder.default_shape_cfg.margin = 0.0
        robot_builder.default_shape_cfg.gap = 0.0

        msg.notif("Loading USD asset and adding it to the model builder...")
        robot_builder.add_usd(
            asset_file,
            force_show_colliders=True,
            force_position_velocity_actuation=not self.explicit_control,
            enable_self_collisions=False,
            hide_collision_shapes=True,
            collapse_fixed_joints=False,
            apply_up_axis_from_stage=True,
        )

        if self.explicit_control:
            for dof_i, coord_i, kp, kd in _iter_actuated_dofs(robot_builder, JOINT_GAINS):
                robot_builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.EFFORT)
                robot_builder.joint_target_ke[dof_i] = 0.0
                robot_builder.joint_target_kd[dof_i] = 0.0
                clamping = None
                if dof_i < len(robot_builder.joint_effort_limit):
                    max_f = robot_builder.joint_effort_limit[dof_i]
                    if max_f > 0.0:
                        clamping = [(newton.actuators.ClampingMaxEffort, {"max_effort": max_f})]
                robot_builder.add_actuator(
                    newton.actuators.ControllerPD,
                    index=dof_i,
                    pos_index=coord_i,
                    kp=kp * self.kp_scale,
                    kd=kd * self.kd_scale,
                    clamping=clamping,
                )
        else:
            for dof_i, _coord_i, kp, kd in _iter_actuated_dofs(robot_builder, JOINT_GAINS):
                robot_builder.joint_target_ke[dof_i] = kp * self.kp_scale
                robot_builder.joint_target_kd[dof_i] = kd * self.kd_scale

        builder = newton.ModelBuilder()
        builder.replicate(robot_builder, self.world_count)
        builder.color()
        return builder

    def _get_initial_animation_pose(self, model_file: str, animation_file: str):
        builder = self._create_builder(model_file, "kamino")
        sim_dt = self.frame_dt / self.sim_substeps
        model = builder.finalize()

        state = model.state()

        stage = Usd.Stage.Open(model_file)
        animation_joint_paths = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            for schema in prim.GetAppliedSchemas()
            if "PhysicsDriveAPI" in schema
        ]
        animation_data = init_animation(
            model,
            animation_file,
            animation_joint_paths,
            target_dt=sim_dt,
        )

        solver_config = newton.solvers.SolverKamino.Config.from_model(model)
        solver_config.use_fk_solver = True
        solver_kamino = newton.solvers.SolverKamino(model=model, config=solver_config)

        joint_q_host = state.joint_q.numpy().copy()
        joint_q_host[animation_data.animation_coord_indices] = animation_data.animation_host[0]
        joint_q = wp.array(joint_q_host, dtype=wp.float32, device=model.device)

        if HAS_OLD_RESET:
            solver_kamino.reset(state_out=state, joint_q=joint_q)
            # Updating joint state from body state, since the joint state input to
            # the Kamino FK is wrong/inconsistent for all non-actuated joints.
            newton.eval_ik(
                model=model,
                state=state,
                joint_q=state.joint_q,
                joint_qd=state.joint_qd,
            )
        else:
            reset_config = newton.solvers.SolverKamino.ResetConfig(
                body_poses=newton.solvers.SolverKamino.ResetConfig.FromJointQ(joint_q)
            )
            solver_kamino.reset(state, config=reset_config)

        joint_q_pose = state.joint_q.numpy()
        body_q_pose = state.body_q.numpy()

        return body_q_pose, joint_q_pose

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda and not self.run_fk and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    # simulate() performs one frame's worth of updates
    def simulate(self):
        if self.run_fk:
            joint_q_host = self.state_0.joint_q.numpy().copy()
            joint_q_host[self._animation_data.animation_coord_indices] = self._animation_data.animation_host[
                self.sim_frame + 1
            ]
            joint_q = wp.array(joint_q_host, dtype=wp.float32, device=self.model.device)
            if HAS_OLD_RESET:
                self.solver.reset(state_out=self.state_0, joint_q=joint_q)
            else:
                reset_config = newton.solvers.SolverKamino.ResetConfig(
                    body_velocities=newton.solvers.SolverKamino.ResetConfig.FromJointQ(joint_q),
                )
                self.solver.reset(self.state_0, config=reset_config)
                return

        for i in range(self.sim_substeps):
            update_animation_targets(self._animation_data, self.control)

            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)

            if self.contacts is not None:
                self.collision_pipeline.collide(self.state_0, self.contacts)

            if self.explicit_control:
                # Step actuators
                self.control.joint_f.zero_()
                for actuator, state_0, state_1 in zip(
                    self.model.actuators,
                    self.actuator_states_0,
                    self.actuator_states_1,
                    strict=True,
                ):
                    actuator.step(self.state_0, self.control, state_0, state_1, self.sim_dt)
                self.actuator_states_0, self.actuator_states_1 = (
                    self.actuator_states_1,
                    self.actuator_states_0,
                )

            # Step simulation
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

            # Get current actuator position and position target
            animation_coord_indices = self._animation_data.animation_coord_indices
            animation_indices = self._animation_data.animation_indices.numpy()
            target_pos = self.control.joint_target_pos.numpy()[animation_indices]
            effective_pos = self.state_0.joint_q.numpy()[animation_coord_indices]
            self.actuator_position.append(effective_pos)
            self.actuator_target_position.append(target_pos)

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
            "--control-mode",
            type=str,
            default="implicit",
            choices=("implicit", "explicit"),
            help="Implicit or explicit control mode.",
        )
        parser.add_argument(
            "--gain-scale",
            type=float,
            default=1.0,
            help="Multiplier on PD gains.",
        )
        parser.add_argument(
            "--kd-scale",
            type=float,
            default=None,
            help="Optional separate multiplier on kd. Defaults to --gain-scale.",
        )
        parser.add_argument(
            "--passive-damping",
            type=float,
            default=0.5,
            help="Passive joint damping (N.m.s/rad) applied to every non-base DOF (MuJoCo).",
        )
        parser.add_argument(
            "--sim-substeps",
            type=int,
            default=2,
            help="Inner solver steps per visualization frame (100 Hz frame / substeps).",
        )
        parser.add_argument(
            "--iterations",
            type=int,
            default=None,
            help="Number of iterations used in the solver. Defaults to None, in which case a solver-specific default will be used.",
        )
        parser.add_argument(
            "--mujoco-solref",
            type=float,
            nargs=2,
            default=[0.005, 2.0],
            help="MuJoCo equality constraint solref parameters. Defaults to [0.005, 2.0]. MuJoCo defaults are [0.02, 1.0].",
        )
        parser.add_argument(
            "--mujoco-solimp",
            type=float,
            nargs=5,
            default=[0.98, 0.995, 0.001, 0.5, 2.0],
            help="MuJoCo equality constraint solref parameters. Defaults to [0.98, 0.995, 0.001, 0.5, 2.0]. MuJoCo defaults are [0.9, 0.95, 0.001, 0.5, 2.0].",
        )
        parser.add_argument(
            "--solver",
            type=str,
            default="kamino",
            choices=("kamino", "xpbd", "vbd", "mujoco", "fk"),
            help="Solver backend to use.",
        )
        parser.add_argument(
            "--shell-model",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Whether the shell of the model should be visible.",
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
    # wp.set_device("cpu")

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
        camera_pos = wp.vec3(2.58, 1.92, 1.62)
        pitch = -12.2
        yaw = -142.6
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
