# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

###########################################################################
# Example: Iron Man simulation with Newton ViewerGL
#
# Same as example_sim_iron_man.py but uses Newton's ViewerGL instead of
# ViewerKamino for better rendering (materials, shadows, lighting).
# Requires building a parallel Newton model from the same USD for the
# viewer, with COM-to-body-frame conversion during rendering.
###########################################################################

import argparse
import glob
import os
import threading

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.solvers.kamino._src.core.bodies import convert_body_com_to_origin
from newton._src.solvers.kamino._src.core.builder import ModelBuilderKamino
from newton._src.solvers.kamino._src.core.joints import JointActuationType
from newton._src.solvers.kamino._src.core.types import float32, int32
from newton._src.solvers.kamino._src.linalg.linear import LinearSolverTypeToName as LinearSolverShorthand
from newton._src.solvers.kamino._src.models.builders.utils import (
    add_ground_box,
    make_homogeneous_builder,
)
from newton._src.solvers.kamino._src.utils import logger as msg
from newton._src.solvers.kamino._src.utils.control import AnimationJointReference, JointSpacePIDController
from newton._src.solvers.kamino._src.utils.io.usd import USDImporter
from newton._src.solvers.kamino._src.utils.sim import SimulationLogger, Simulator
from newton._src.solvers.kamino.examples import get_examples_output_path, run_headless
from newton._src.viewer import ViewerGL

###
# Module configs
###

wp.set_module_options({"enable_backward": False})


###
# Kernels
###


@wp.kernel
def _pd_control_callback(
    # Inputs:
    decimation: int32,
    model_info_joint_coords_offset: wp.array(dtype=int32),
    model_info_joint_dofs_offset: wp.array(dtype=int32),
    model_info_joint_actuated_coords_offset: wp.array(dtype=int32),
    model_info_joint_actuated_dofs_offset: wp.array(dtype=int32),
    model_joints_wid: wp.array(dtype=int32),
    model_joints_act_type: wp.array(dtype=int32),
    model_joint_num_coords: wp.array(dtype=int32),
    model_joint_num_dofs: wp.array(dtype=int32),
    model_joint_coords_offset: wp.array(dtype=int32),
    model_joint_dofs_offset: wp.array(dtype=int32),
    model_joint_actuated_coords_offset: wp.array(dtype=int32),
    model_joint_actuated_dofs_offset: wp.array(dtype=int32),
    data_time_steps: wp.array(dtype=int32),
    animation_frame: wp.array(dtype=int32),
    animation_q_j_ref: wp.array2d(dtype=float32),
    animation_dq_j_ref: wp.array2d(dtype=float32),
    # Outputs:
    control_q_j_ref: wp.array(dtype=float32),
    control_dq_j_ref: wp.array(dtype=float32),
    control_tau_j_ref: wp.array(dtype=float32),
):
    """
    A kernel to compute joint-space PID control outputs for force-actuated joints.
    """
    # Retrieve the the joint index from the thread indices
    jid = wp.tid()

    # Retrieve the joint actuation type
    act_type = model_joints_act_type[jid]

    # Retrieve the world index from the thread indices
    wid = model_joints_wid[jid]

    # Retrieve the current simulation step
    step = data_time_steps[wid]

    # Only proceed for force actuated joints and at
    # simulation steps matching the control decimation
    if act_type != JointActuationType.POSITION_VELOCITY or step % decimation != 0:
        return

    # Retrieve joint-specific mode info
    num_coords_j = model_joint_num_coords[jid]
    num_dofs_j = model_joint_num_dofs[jid]
    coords_offset_j = model_joint_coords_offset[jid]
    dofs_offset_j = model_joint_dofs_offset[jid]
    actuated_coords_offset_j = model_joint_actuated_coords_offset[jid]
    actuated_dofs_offset_j = model_joint_actuated_dofs_offset[jid]

    # Retrieve the offset of the world's joints in the global DoF vector
    world_coords_offset = model_info_joint_coords_offset[wid]
    world_dofs_offset = model_info_joint_dofs_offset[wid]
    world_actuated_coords_offset = model_info_joint_actuated_coords_offset[wid]
    world_actuated_dofs_offset = model_info_joint_actuated_dofs_offset[wid]

    # Retrieve the current frame of the animation reference for the world
    frame = animation_frame[wid]

    # Compute the global DoF offset of the joint
    coords_offset_j += world_coords_offset
    dofs_offset_j += world_dofs_offset
    actuated_coords_offset_j += world_actuated_coords_offset
    actuated_dofs_offset_j += world_actuated_dofs_offset

    # Copy the joint reference coordinates and velocities
    # from the animation data to the controller data
    for coord in range(num_coords_j):
        joint_coord_index = coords_offset_j + coord
        actuator_coord_index = actuated_coords_offset_j + coord
        control_q_j_ref[joint_coord_index] = animation_q_j_ref[frame, actuator_coord_index]
    for dof in range(num_dofs_j):
        joint_dof_index = dofs_offset_j + dof
        actuator_dof_index = actuated_dofs_offset_j + dof
        control_dq_j_ref[joint_dof_index] = animation_dq_j_ref[frame, actuator_dof_index]
        control_tau_j_ref[joint_coord_index] = 0.0  # No feed-forward term in this example


###
# Launchers
###


def pd_control_callback(sim: Simulator, animation: AnimationJointReference, decimation: int = 1):
    wp.launch(
        _pd_control_callback,
        dim=sim.model.size.sum_of_num_joints,
        inputs=[
            # Inputs
            int32(decimation),
            sim.model.info.joint_coords_offset,
            sim.model.info.joint_dofs_offset,
            sim.model.info.joint_actuated_coords_offset,
            sim.model.info.joint_actuated_dofs_offset,
            sim.model.joints.wid,
            sim.model.joints.act_type,
            sim.model.joints.num_coords,
            sim.model.joints.num_dofs,
            sim.model.joints.coords_offset,
            sim.model.joints.dofs_offset,
            sim.model.joints.actuated_coords_offset,
            sim.model.joints.actuated_dofs_offset,
            sim.solver.data.time.steps,
            animation.data.frame,
            animation.data.q_j_ref,
            animation.data.dq_j_ref,
            # Outputs:
            sim.control.q_j_ref,
            sim.control.dq_j_ref,
            sim.control.tau_j_ref,
        ],
    )


###
# Example class
###


class Example:
    def __init__(
        self,
        device: wp.DeviceLike = None,
        num_worlds: int = 1,
        max_steps: int = 1000,
        use_cuda_graph: bool = False,
        implicit_pd: bool = False,
        gravity: bool = True,
        ground: bool = True,
        logging: bool = False,
        linear_solver: str = "LLTB",
        linear_solver_maxiter: int = 0,
        avoid_graph_conditionals: bool = False,
        headless: bool = False,
        record_video: bool = False,
        async_save: bool = False,
    ):
        # Initialize target frames per second and corresponding time-steps
        self.fps = 100
        self.sim_dt = 0.01 if implicit_pd else 0.001
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = max(1, round(self.frame_dt / self.sim_dt))
        self.sim_time = 0.0
        self.max_steps = max_steps

        # Cache the device and other internal flags
        self.device = device
        self.use_cuda_graph: bool = use_cuda_graph
        self.logging: bool = logging
        self.implicit_pd: bool = implicit_pd

        # Load the Iron Man USD and add it to the builder
        root_path = "D:/gmaloisel/Documents/Quick access shortcuts/Kamino - Data/kamino-assets-disney/usda/"
        model_path = root_path + "IronMan.usda/IronMan_robopt.usda"
        ground_height = -0.84514405
        top_height = 1.98352743
        hor_size = 1.688288111918465

        # Create a Kamino model builder from the imported USD
        msg.notif("Constructing Kamino builder from imported USD ...")
        with wp.ScopedTimer("Creating builder"):
            importer = USDImporter()
            self.builder: ModelBuilderKamino = make_homogeneous_builder(
                num_worlds=num_worlds,
                build_fn=importer.import_from,
                load_drive_dynamics=implicit_pd,
                load_static_geometry=True,
                source=model_path,
                use_angular_drive_scaling=True,
            )
        msg.info("total mass: %f", self.builder.worlds[0].mass_total)
        msg.info("total diag inertia: %f", self.builder.worlds[0].inertia_total)

        # Add a static collision geometry for the plane
        if ground:
            for w in range(num_worlds):
                add_ground_box(self.builder, world_index=w, z_offset=ground_height)

        # Set gravity
        for w in range(self.builder.num_worlds):
            self.builder.gravity[w].enabled = False

        # Set joint armatures, and verify that correct gains were loaded from the USD file
        for joint in (joint_ for joints in self.builder.joints for joint_ in joints):
            if joint.is_dynamic or joint.is_implicit_pd:
                joint.a_j = [0.011]  # Set joint armature according to Dynamixel XH540-V150 specs
                joint.b_j = [0.044]  # Set joint damping according to Dynamixel XH540-V150 specs
                joint.k_p_j[0] = 50.0
                joint.k_d_j[0] = 5.0

        # Build Newton model (needed for ViewerGL rendering)
        msg.notif("Constructing Newton model for viewer ...")
        robot_builder_newton = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverKamino.register_custom_attributes(robot_builder_newton)
        robot_builder_newton.default_shape_cfg.margin = 0.0
        robot_builder_newton.default_shape_cfg.gap = 0.0
        robot_builder_newton.add_usd(
            model_path,
            joint_ordering=None,
            force_show_colliders=True,
            force_position_velocity_actuation=True,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )
        newton_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for _ in range(num_worlds):
            newton_builder.add_world(robot_builder_newton)
        if ground:
            newton_builder.add_ground_plane()
        self._newton_model = newton_builder.finalize(skip_validation_joints=True)
        self._newton_model.shape_margin.fill_(0.0)
        self._newton_model.shape_gap.fill_(1e-5)

        # Set solver config
        config = Simulator.Config()
        config.dt = self.sim_dt
        config.collision_detector.pipeline = "unified"  # Select from {"primitive", "unified"}
        config.solver.sparse_jacobian = True
        config.solver.sparse_dynamics = True
        config.solver.integrator = "moreau"  # Select from {"euler", "moreau"}
        config.solver.problem.alpha = 0.4
        config.solver.problem.beta = 0.011
        config.solver.problem.gamma = 0.05
        config.solver.padmm.primal_tolerance = 1e-6
        config.solver.padmm.dual_tolerance = 1e-6
        config.solver.padmm.compl_tolerance = 1e-6
        config.solver.padmm.max_iterations = 150
        config.solver.padmm.eta = 1e-5
        config.solver.padmm.rho_0 = 0.02  # try 0.02 for Balanced update
        config.solver.padmm.rho_min = 0.05
        config.solver.padmm.penalty_update_method = "fixed"  # try "balanced"
        config.solver.use_solver_acceleration = True
        config.solver.warmstart_mode = "containers"
        config.solver.contact_warmstart_method = "geom_pair_net_force"
        config.solver.collect_solver_info = False
        config.solver.compute_metrics = logging and not use_cuda_graph
        linear_solver_cls = {v: k for k, v in LinearSolverShorthand.items()}[linear_solver.upper()]
        config.solver.linear_solver_type = linear_solver_cls
        config.solver.linear_solver_kwargs = {"maxiter": linear_solver_maxiter} if linear_solver_maxiter > 0 else {}
        config.solver.avoid_graph_conditionals = avoid_graph_conditionals
        config.solver.angular_velocity_damping = 0.0

        # Create a simulator
        msg.notif("Building the simulator...")
        with wp.ScopedTimer("Creating model and simulator"):
            self.sim = Simulator(builder=self.builder, config=config, device=device)

        # Load animation data for Iron Man
        animation_asset = os.path.join(root_path, "../robopt/IronMan/animation/iron_man_animation_resampled_100fps.npy")
        animation_np = np.load(animation_asset, allow_pickle=True)
        msg.debug("animation_np (shape={%s}):\n{%s}\n", animation_np.shape, animation_np)

        # Compute animation time step and rate
        animation_dt = 0.01  # 100 fps
        animation_rate = round(animation_dt / config.dt)
        msg.info(f"animation_dt: {animation_dt}")
        msg.info(f"animation_rate: {animation_rate}")

        # Create a joint-space animation reference generator
        self.animation = AnimationJointReference(
            model=self.sim.model,
            data=animation_np,
            data_dt=animation_dt,
            target_dt=config.dt,
            decimation=1,
            rate=1,
            loop=False,
            use_fd=True,
            device=device,
        )

        # Create a joint-space PID controller
        njaq = self.sim.model.size.sum_of_num_actuated_joint_dofs
        K_p = 80.0 * np.ones(njaq, dtype=np.float32)
        K_d = 0.1 * np.ones(njaq, dtype=np.float32)
        K_i = 0.01 * np.ones(njaq, dtype=np.float32)
        decimation = 1 * np.ones(self.sim.model.size.num_worlds, dtype=np.int32)
        self.controller = JointSpacePIDController(
            model=self.sim.model, K_p=K_p, K_i=K_i, K_d=K_d, decimation=decimation, device=device
        )

        # Define a callback function to reset the controller
        def reset_jointspace_pid_control_callback(simulator: Simulator):
            self.animation.reset(q_j_ref_out=self.controller.data.q_j_ref, dq_j_ref_out=self.controller.data.dq_j_ref)
            self.controller.reset(model=simulator.model, state=simulator.state)

        # Define a callback function to wrap the execution of the controller
        def compute_jointspace_pid_control_callback(simulator: Simulator):
            if self.implicit_pd:
                pass
                # self.animation.advance(time=simulator.solver.data.time)
                # pd_control_callback(sim=simulator, animation=self.animation, decimation=decimation[0])
            else:
                pass
                # self.animation.step(
                #    time=simulator.solver.data.time,
                #    q_j_ref_out=self.controller.data.q_j_ref,
                #    dq_j_ref_out=self.controller.data.dq_j_ref,
                # )
                ##self.controller.compute(
                #    model=simulator.model,
                #    state=simulator.state,
                #    time=simulator.solver.data.time,
                #    control=simulator.control,
                # )

        # Set the reference tracking generation & control callbacks into the simulator
        # self.sim.set_post_reset_callback(reset_jointspace_pid_control_callback)
        # self.sim.set_control_callback(compute_jointspace_pid_control_callback)

        # Initialize the data logger
        self.logger: SimulationLogger | None = None
        if self.logging:
            msg.notif("Creating the sim data logger...")
            self.logger = SimulationLogger(self.max_steps, self.sim, self.builder, self.controller)

        # Initialize the Newton 3D viewer (ViewerGL)
        self.viewer: ViewerGL | None = None
        self._newton_state: newton.State | None = None
        self._record_video = record_video and not headless
        self._async_save = async_save
        self._video_folder: str | None = None
        self._img_idx = 0
        self._frame_buffer = None
        if not headless:
            msg.notif("Creating the Newton 3D viewer...")
            self.viewer = ViewerGL()
            self.viewer.set_model(self._newton_model)
            self._newton_state = self._newton_model.state()

            # Set up video recording folder
            if self._record_video:
                self._video_folder = os.path.join(get_examples_output_path(), "iron_man/frames")
                os.makedirs(self._video_folder, exist_ok=True)
                msg.info(f"Frame recording enabled ({'async' if async_save else 'sync'} mode)")
                msg.info(f"Frames will be saved to: {self._video_folder}")

            # Position camera to frame the model
            camera_height = 0.5 * (ground_height + top_height)
            cam_fov_y = np.radians(60.0)  # Default ViewerGL FOV
            model_half_height = 0.5 * (top_height - ground_height)
            target_half_height = model_half_height + 0.5 * hor_size * np.tan(0.5 * cam_fov_y)
            camera_dist = target_half_height / np.tan(0.5 * cam_fov_y)
            self.viewer.set_camera(
                wp.vec3f(0.5 * np.sqrt(2) * camera_dist, 0.5 * np.sqrt(2) * camera_dist, camera_height), 0.0, -135.0
            )

        # Declare and initialize the optional computation graphs
        # NOTE: These are used for most efficient GPU runtime
        self.reset_graph = None
        self.step_graph = None
        self.simulate_graph = None

        # Capture CUDA graph if requested and available
        self.capture()

        # Warm-start the simulator before rendering
        # NOTE: This compiles and loads the warp kernels prior to execution
        msg.notif("Warming up simulator...")
        self.step_once()
        self.reset()

    def capture(self):
        """Capture CUDA graph if requested and available."""
        if self.use_cuda_graph:
            msg.info("Running with CUDA graphs...")
            with wp.ScopedCapture(self.device) as reset_capture:
                self.sim.reset()
            self.reset_graph = reset_capture.graph
            with wp.ScopedCapture(self.device) as step_capture:
                self.sim.step()
            self.step_graph = step_capture.graph
            with wp.ScopedCapture(self.device) as sim_capture:
                self.simulate()
            self.simulate_graph = sim_capture.graph
        else:
            msg.info("Running with kernels...")

    def simulate(self):
        """Run simulation substeps."""
        for _i in range(self.sim_substeps):
            self.sim.step()
            if not self.use_cuda_graph and self.logging:
                self.logger.log()

    def reset(self):
        """Reset the simulation."""
        if self.reset_graph:
            wp.capture_launch(self.reset_graph)
        else:
            self.sim.reset()
        if not self.use_cuda_graph and self.logging:
            self.logger.reset()
            self.logger.log()

    def step_once(self):
        """Run the simulation for a single time-step."""
        if self.step_graph:
            wp.capture_launch(self.step_graph)
        else:
            self.sim.step()
        if not self.use_cuda_graph and self.logging:
            self.logger.log()

    def step(self):
        """Step the simulation."""
        if self.simulate_graph:
            wp.capture_launch(self.simulate_graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        """Render the current frame using Newton's ViewerGL."""
        if self.viewer is not None:
            self.viewer.begin_frame(self.sim_time)
            # Kamino q_i is COM-frame; ViewerGL expects body-frame-origin poses
            convert_body_com_to_origin(
                body_com=self.sim.model.bodies.i_r_com_i,
                body_q_com=self.sim.state.q_i,
                body_q=self._newton_state.body_q,
            )
            self.viewer.log_state(self._newton_state)
            self.viewer.end_frame()
            if self._record_video:
                self._capture_frame()

    def _capture_frame(self):
        """Capture and save the current rendered frame as a PNG."""
        try:
            from PIL import Image
        except ImportError:
            msg.warning("PIL not installed. Install with: pip install pillow")
            return

        frame = self.viewer.get_frame(target_image=self._frame_buffer)
        if self._frame_buffer is None:
            self._frame_buffer = frame

        frame_np = frame.numpy()
        image = Image.fromarray(frame_np, mode="RGB")
        filename = os.path.join(self._video_folder, f"{self._img_idx:05d}.png")

        if self._async_save:
            threading.Thread(target=image.save, args=(filename,), daemon=False).start()
        else:
            image.save(filename)

        self._img_idx += 1

    def generate_video(self, output_filename: str = "recording.mp4", fps: int = 100, keep_frames: bool = False):
        """Generate MP4 video from recorded PNG frames."""
        try:
            import imageio_ffmpeg as ffmpeg  # noqa: PLC0415
        except ImportError:
            msg.warning("imageio-ffmpeg not installed. Install with: pip install imageio-ffmpeg")
            return
        try:
            from PIL import Image
        except ImportError:
            msg.warning("PIL not installed. Install with: pip install pillow")
            return

        frame_files = sorted(glob.glob(os.path.join(self._video_folder, "*.png")))
        if not frame_files:
            msg.warning(f"No PNG frames found in {self._video_folder}")
            return

        first_img = Image.open(frame_files[0])
        w, h = first_img.size
        even_w = w if w % 2 == 0 else w + 1
        even_h = h if h % 2 == 0 else h + 1
        needs_pad = even_w != w or even_h != h
        size = (even_w, even_h)

        msg.info(f"Generating video from {len(frame_files)} frames at {even_w}x{even_h}...")
        writer = ffmpeg.write_frames(
            output_filename,
            size=size,
            fps=fps,
            codec="libx264",
            macro_block_size=1,
            quality=5,
        )
        writer.send(None)
        for frame_path in frame_files:
            img = Image.open(frame_path)
            if needs_pad:
                padded = Image.new("RGB", size)
                padded.paste(img)
                img = padded
            writer.send(np.array(img))
        writer.close()
        msg.info(f"Video saved to: {output_filename}")

        if not keep_frames:
            for f in frame_files:
                os.remove(f)

    def test(self):
        """Test function for compatibility."""
        pass

    def plot(self, path: str | None = None, show: bool = False, keep_frames: bool = False):
        """
        Plot logged data.

        Args:
            path: Output directory path
            show: If True, display plots after saving
            keep_frames: If True, keep PNG frames after video creation
        """
        # Plot the animation sequence references
        animation_path = os.path.join(path, "animation_references.png") if path is not None else None
        self.animation.plot(path=animation_path, show=show)

        # Optionally plot the logged simulation data
        if self.logging:
            self.logger.plot_solver_info(path=path, show=show)
            self.logger.plot_joint_tracking(path=path, show=show)
            self.logger.plot_solution_metrics(path=path, show=show)


###
# Main function
###


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iron Man simulation example (Newton ViewerGL)")
    parser.add_argument("--device", type=str, default=None, help="The compute device to use")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=False, help="Run in headless mode")
    parser.add_argument("--num-worlds", type=int, default=1, help="Number of worlds to simulate in parallel")
    parser.add_argument("--num-steps", type=int, default=1, help="Number of steps for headless mode")
    parser.add_argument(
        "--implicit-pd",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enables implicit PD control of joints",
    )
    parser.add_argument(
        "--gravity", action=argparse.BooleanOptionalAction, default=True, help="Enables gravity in the simulation"
    )
    parser.add_argument(
        "--ground", action=argparse.BooleanOptionalAction, default=True, help="Adds a ground plane to the simulation"
    )
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True, help="Use CUDA graphs")
    parser.add_argument("--clear-cache", action=argparse.BooleanOptionalAction, default=False, help="Clear warp cache")
    parser.add_argument(
        "--logging", action=argparse.BooleanOptionalAction, default=False, help="Enable logging of simulation data"
    )
    parser.add_argument(
        "--show-plots", action=argparse.BooleanOptionalAction, default=False, help="Show plots of logging data"
    )
    parser.add_argument("--test", action=argparse.BooleanOptionalAction, default=False, help="Run tests")
    parser.add_argument(
        "--record-video",
        type=str,
        choices=["sync", "async"],
        default=None,
        help="Enable frame recording: 'sync' for synchronous, 'async' for asynchronous (non-blocking)",
    )
    parser.add_argument(
        "--linear-solver",
        default="CR",
        choices=LinearSolverShorthand.values(),
        type=str.upper,
        help="Linear solver to use",
    )
    parser.add_argument(
        "--linear-solver-maxiter", default=15, type=int, help="Max number of iterations for iterative linear solvers"
    )
    parser.add_argument(
        "--avoid-graph-conditionals",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Avoid CUDA graph conditional nodes in iterative solvers",
    )
    args = parser.parse_args()

    # Set global numpy configurations
    np.set_printoptions(linewidth=20000, precision=6, threshold=10000, suppress=True)  # Suppress scientific notation

    # Clear warp cache if requested
    if args.clear_cache:
        wp.clear_kernel_cache()
        wp.clear_lto_cache()

    # TODO: Make optional
    # Set the verbosity of the global message logger
    msg.set_log_level(msg.LogLevel.INFO)

    # Set device if specified, otherwise use Warp's default
    if args.device:
        device = wp.get_device(args.device)
        wp.set_device(device)
    else:
        device = wp.get_preferred_device()

    # Determine if CUDA graphs should be used for execution
    can_use_cuda_graph = device.is_cuda and wp.is_mempool_enabled(device)
    use_cuda_graph = can_use_cuda_graph and args.cuda_graph
    msg.info(f"can_use_cuda_graph: {can_use_cuda_graph}")
    msg.info(f"use_cuda_graph: {use_cuda_graph}")
    msg.info(f"device: {device}")

    # Create example instance
    example = Example(
        device=device,
        use_cuda_graph=use_cuda_graph,
        num_worlds=args.num_worlds,
        linear_solver=args.linear_solver,
        linear_solver_maxiter=args.linear_solver_maxiter,
        avoid_graph_conditionals=args.avoid_graph_conditionals,
        max_steps=args.num_steps,
        implicit_pd=args.implicit_pd,
        gravity=args.gravity,
        ground=args.ground,
        headless=args.headless,
        logging=args.logging,
        record_video=args.record_video is not None and not args.headless,
        async_save=args.record_video == "async",
    )

    # Run a brute-force simulation loop if headless
    if args.headless:
        msg.notif("Running in headless mode...")
        run_headless(example, progress=True)

    # Otherwise launch using Newton's built-in runtime
    else:
        msg.notif("Running in Viewer mode...")
        newton.examples.run(example, args)

    # Generate video / plot logged data after the viewer is closed
    if args.record_video or args.logging:
        OUTPUT_PATH = os.path.join(get_examples_output_path(), "iron_man")
        os.makedirs(OUTPUT_PATH, exist_ok=True)
        if args.logging:
            example.plot(path=OUTPUT_PATH, show=args.show_plots)
        if args.record_video and example._record_video:
            output_video = os.path.join(OUTPUT_PATH, "recording.mp4")
            example.generate_video(output_filename=output_video, fps=example.fps)
