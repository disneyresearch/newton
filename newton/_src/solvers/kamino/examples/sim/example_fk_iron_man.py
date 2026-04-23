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

import argparse
import os

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.solvers.kamino._src.core.builder import ModelBuilderKamino
from newton._src.solvers.kamino._src.linalg.linear import LinearSolverTypeToName as LinearSolverShorthand
from newton._src.solvers.kamino._src.models.builders.utils import (
    add_ground_box,
    make_homogeneous_builder,
)
from newton._src.solvers.kamino._src.utils import logger as msg
from newton._src.solvers.kamino._src.utils.io.usd import USDImporter
from newton._src.solvers.kamino._src.utils.sim import SimulationLogger, Simulator, ViewerKamino
from newton._src.solvers.kamino.config import ForwardKinematicsSolverConfig
from newton._src.solvers.kamino.examples import get_examples_output_path, run_headless

###
# Module configs
###

wp.set_module_options({"enable_backward": False})

KAMINO_ASSETS_DISNEY_PATH = "D:/gmaloisel/Documents/Quick access shortcuts/Kamino - Data/kamino-assets-disney/"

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
        self.fps = 30
        self.sim_dt = 1 / self.fps  # 0.01 if implicit_pd else 0.001
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = max(1, round(self.frame_dt / self.sim_dt))
        self.max_steps = max_steps

        # Cache the device and other internal flags
        self.device = device
        self.use_cuda_graph: bool = use_cuda_graph
        self.logging: bool = logging
        self.implicit_pd: bool = implicit_pd

        # Load the Iron Man USD and add it to the builder
        root_path = os.path.join(KAMINO_ASSETS_DISNEY_PATH, "usda/")
        model_name = "IronMan"  # Full model
        # model_name = "iron_man_no_hands"  # Debug version without hands
        # model_name = "iron_man_left_hand"  # Debug version without only the left hand
        # model_name = "iron_man_right_hand"  # Debug version without only the right hand
        model_dir_path = os.path.join(root_path, model_name)
        model_path = os.path.join(model_dir_path, f"{model_name}.usda")
        ground_height = -0.84514405
        top_height = 1.98352743
        hor_size = 1.688288111918465

        # Create a model builder from the imported USD
        msg.notif("Constructing builder from imported USD ...")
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

        # Finalize model
        model = self.builder.finalize(device=device)

        # Add a static collision geometry for the plane
        if ground:
            for w in range(num_worlds):
                add_ground_box(self.builder, world_index=w, z_offset=ground_height)

        # Set solver config
        config = Simulator.Config()
        config.dt = self.sim_dt
        config.solver.use_fk_solver = True
        config.solver.fk = ForwardKinematicsSolverConfig()
        config.solver.fk.reset_state = False

        # Create a simulator
        msg.notif("Building the simulator...")
        with wp.ScopedTimer("Creating model and simulator"):
            self.sim = Simulator(builder=self.builder, config=config, device=device)

        # Initialize array for controls
        self.actuators_q = wp.zeros(
            shape=(model.size.sum_of_num_actuated_joint_coords), dtype=wp.float32, device=device
        )

        # Load animation data for Iron Man
        animation_asset = os.path.join(model_dir_path, "animation_100fps.npy")
        self.animation_np = np.load(animation_asset, allow_pickle=True)
        msg.debug("animation_np (shape={%s}):\n{%s}\n", self.animation_np.shape, self.animation_np)

        # Compute animation time step and rate
        animation_dt = self.frame_dt  # 0.01  # 100 fps
        animation_rate = round(animation_dt / config.dt)
        msg.info(f"animation_dt: {animation_dt}")
        msg.info(f"animation_rate: {animation_rate}")
        self.step_id = 0
        self.num_time_steps = self.animation_np.shape[0]

        # Initialize the data logger
        self.logger: SimulationLogger | None = None
        if self.logging:
            msg.notif("Creating the sim data logger...")
            self.logger = SimulationLogger(self.max_steps, self.sim, self.builder, self.controller)

        # Initialize the 3D viewer
        self.viewer: ViewerKamino | None = None
        if not headless:
            msg.notif("Creating the 3D viewer...")
            # Set up video recording folder
            video_folder = None
            if record_video:
                video_folder = os.path.join(get_examples_output_path(), "iron_man/frames")
                os.makedirs(video_folder, exist_ok=True)
                msg.info(f"Frame recording enabled ({'async' if async_save else 'sync'} mode)")
                msg.info(f"Frames will be saved to: {video_folder}")

            self.viewer = ViewerKamino(
                builder=self.builder,
                simulator=self.sim,
                record_video=record_video,
                video_folder=video_folder,
                async_save=async_save,
            )

            camera_height = 0.5 * (ground_height + top_height)
            cam_fov_y = np.radians(self.viewer.camera.fov)
            model_half_height = 0.5 * (top_height - ground_height)
            target_half_height = model_half_height + 0.5 * hor_size * np.tan(0.5 * cam_fov_y)
            camera_dist = target_half_height / np.tan(0.5 * cam_fov_y)
            self.viewer.set_camera(
                wp.vec3f(0.5 * np.sqrt(2) * camera_dist, 0.5 * np.sqrt(2) * camera_dist, camera_height), 0.0, -135.0
            )

    def simulate(self):
        """Run simulation substeps."""
        for _i in range(self.sim_substeps):
            self.step_once()

    def reset(self):
        """Reset the simulation."""
        self.step_id = 0
        self.sim.reset()

    def step_once(self):
        """Run the simulation for a single time-step."""
        self.step_id = (self.step_id + 1) % self.num_time_steps
        self.actuators_q.assign(self.animation_np[self.step_id])
        self.sim.solver.solver_fk.solve_fk(
            self.actuators_q, self.sim.state.q_i, base_q=None, use_graph=True, verbose=False
        )

    def step(self):
        """Step the simulation."""
        self.simulate()

    def render(self):
        """Render the current frame."""
        if self.viewer:
            self.viewer.render_frame()

    def test(self):
        """Test function for compatibility."""
        pass

    def plot(self, path: str | None = None, show: bool = False, keep_frames: bool = False):
        """
        Plot logged data and generate video from recorded frames.

        Args:
            path: Output directory path (uses video_folder if None)
            show: If True, display plots after saving
            keep_frames: If True, keep PNG frames after video creation
        """

        # Optionally generate video from recorded frames
        if self.viewer is not None and self.viewer._record_video:
            output_dir = path if path is not None else self.viewer._video_folder
            output_path = os.path.join(output_dir, "recording.mp4")
            if os.path.exists(output_path):
                for i in range(100):
                    output_path = os.path.join(output_dir, f"recording_{i:02d}.mp4")
                    if not os.path.exists(output_path):
                        break
            self.viewer.generate_video(output_filename=output_path, fps=self.fps, keep_frames=keep_frames)


###
# Main function
###


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iron Man simulation example")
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
        "--record",
        type=str,
        choices=["sync", "async"],
        default=True,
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
        record_video=args.record is not None and not args.headless,
        async_save=args.record == "async",
    )

    # Run a brute-force simulation loop if headless
    if args.headless:
        msg.notif("Running in headless mode...")
        run_headless(example, progress=True)

    # Otherwise launch using a debug viewer
    else:
        msg.notif("Running in Viewer mode...")

        # Launch the example using Newton's built-in runtime
        newton.examples.run(example, args)

    # Plot logged data after the viewer is closed
    if args.logging or args.record:
        OUTPUT_PLOT_PATH = os.path.join(get_examples_output_path(), "iron_man")
        os.makedirs(OUTPUT_PLOT_PATH, exist_ok=True)
        example.plot(path=OUTPUT_PLOT_PATH, show=args.show_plots)
