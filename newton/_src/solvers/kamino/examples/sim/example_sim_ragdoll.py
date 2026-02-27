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
from warp.context import Devicelike

import newton
import newton.examples
from newton._src.solvers.kamino.core.builder import ModelBuilder
from newton._src.solvers.kamino.examples import get_examples_output_path, run_headless
from newton._src.solvers.kamino.linalg.linear import LinearSolverTypeToName as LinearSolverShorthand
from newton._src.solvers.kamino.models.builders.utils import (
    add_ground_box,
    make_homogeneous_builder,
)
from newton._src.solvers.kamino.solvers.padmm import PADMMPenaltyUpdate, PADMMWarmStartMode
from newton._src.solvers.kamino.solvers.warmstart import WarmstarterContacts
from newton._src.solvers.kamino.utils import logger as msg
from newton._src.solvers.kamino.utils.io.usd import USDImporter
from newton._src.solvers.kamino.utils.sim import SimulationLogger, Simulator, SimulatorSettings, ViewerKamino

###
# Example class
###


class Example:
    def __init__(
        self,
        device: Devicelike = None,
        num_worlds: int = 1,
        max_steps: int = 1000,
        use_cuda_graph: bool = False,
        joint_dynamics: bool = False,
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
        self.fps = 60
        sim_dt_target = 0.01 if joint_dynamics else 0.001
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = max(1, round(self.frame_dt / sim_dt_target))
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.max_steps = max_steps

        # Cache the device and other internal flags
        self.device = device
        self.use_cuda_graph: bool = use_cuda_graph
        self.logging: bool = logging

        # Pick model
        root_path = "D:/gmaloisel/Documents/Quick access shortcuts/Kamino - Data/kamino-assets-disney/usda/"
        which = 0
        if which == 0:  # BDX (fixed pelvis)
            model_path = root_path + "BDX_fixed_pelvis.usda/BDX_fixed_pelvis_robopt.usda"
            ground_height = -0.34118753
            top_height = 0.29422529
            hor_size = 0.630830843423171
        elif which == 1:  # Misha
            model_path = root_path + "Misha.usda/Misha_robopt.usda"
            ground_height = -0.046935
            top_height = 0.32719702
            hor_size = 0.5533497180490314
        elif which == 2:  # Gazelle
            model_path = root_path + "Gazelle.usda/Gazelle_robopt.usda"
            ground_height = 0.024
            top_height = 1.9647119
            hor_size = 1.311339009370567
        elif which == 3:  # Kansas
            model_path = root_path + "Kansas.usda/Kansas_robopt.usda"
            ground_height = -0.58129031
            top_height = 1.78313203
            hor_size = 2.3935657183743704
        elif which == 4:  # Louis
            model_path = root_path + "Louis.usda/Louis_robopt.usda"
            ground_height = -0.75961003
            top_height = 1.89627037
            hor_size = 3.3656623436200968
        elif which == 5:  # IronMan
            model_path = root_path + "IronMan.usda/IronMan_robopt.usda"
            ground_height = -0.84514405
            top_height = 1.98352743
            hor_size = 1.688288111918465
        elif which == 6:  # A1000
            model_path = root_path + "A1000.usda/A1000_robopt.usda"
            ground_height = -0.50427432
            top_height = 1.81120916
            hor_size = 1.9884896789039248
        self.model_name = model_path.split("/")[-1].split("_")[0]

        # Create a model builder from the imported USD
        msg.notif("Constructing builder from imported USD ...")
        importer = USDImporter()
        self.builder: ModelBuilder = make_homogeneous_builder(
            num_worlds=num_worlds,
            build_fn=importer.import_from,
            load_drive_dynamics=joint_dynamics,
            load_static_geometry=True,
            source=model_path,
        )
        msg.info("total mass: %f", self.builder.worlds[0].mass_total)
        msg.info("total diag inertia: %f", self.builder.worlds[0].inertia_total)

        ground = False
        gravity = True

        # Add a static collision layer and geometry for the plane
        if ground:
            for w in range(num_worlds):
                add_ground_box(self.builder, world_index=w, layer="world", z_offset=ground_height)

        # Set gravity
        for w in range(self.builder.num_worlds):
            self.builder.gravity[w].enabled = gravity

        # Set solver settings
        settings = SimulatorSettings()
        settings.dt = self.sim_dt
        settings.solver.problem.alpha = 0.1
        settings.solver.padmm.primal_tolerance = 1e-6
        settings.solver.padmm.dual_tolerance = 1e-6
        settings.solver.padmm.compl_tolerance = 1e-6
        settings.solver.padmm.max_iterations = 100
        settings.solver.padmm.eta = 1e-5
        settings.solver.padmm.rho_0 = 0.1  # 0.02  # try 0.02 for Balanced update
        settings.solver.padmm.rho_min = 0.01
        settings.solver.padmm.penalty_update_method = PADMMPenaltyUpdate.FIXED  # try BALANCED
        settings.solver.use_solver_acceleration = True
        settings.solver.warmstart_mode = PADMMWarmStartMode.CONTAINERS
        settings.solver.contact_warmstart_method = WarmstarterContacts.Method.GEOM_PAIR_NET_FORCE
        settings.solver.collect_solver_info = False
        settings.solver.compute_metrics = logging and not use_cuda_graph
        linear_solver_cls = {v: k for k, v in LinearSolverShorthand.items()}[linear_solver.upper()]
        settings.solver.linear_solver_type = linear_solver_cls
        settings.solver.linear_solver_kwargs = {"maxiter": linear_solver_maxiter} if linear_solver_maxiter > 0 else {}
        settings.solver.sparse = True
        settings.solver.sparse_jacobian = True
        if avoid_graph_conditionals:
            settings.solver.padmm.max_iterations = 30
            settings.solver.linear_solver_kwargs = {"maxiter": 30}  # , "preconditioner": "jacobi"}
        else:
            settings.solver.padmm.max_iterations = 200
            settings.solver.linear_solver_kwargs = {"maxiter": 15}  # , "preconditioner": "jacobi"}
        settings.solver.avoid_graph_conditionals = avoid_graph_conditionals

        # Create a simulator
        msg.notif("Building the simulator...")
        with wp.ScopedTimer("Build simulator", synchronize=True):
            self.sim = Simulator(builder=self.builder, settings=settings, device=device)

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
                video_folder = os.path.join(get_examples_output_path(), "dr_legs/frames")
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
            # print(f'Limits: {self.sim.solver.data.info.num_limits.numpy()}, contacts: {self.sim.solver.data.info.num_contacts.numpy()}')
            # print(f'tau_j max: {np.max(np.abs(self.sim.solver.data.joints.tau_j.numpy()))}')
        else:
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
        # Optionally plot the logged simulation data
        if self.logging:
            self.logger.plot_solver_info(path=path, show=show)
            self.logger.plot_joint_tracking(path=path, show=show)
            self.logger.plot_solution_metrics(path=path, show=show)

        # Optionally generate video from recorded frames
        if self.viewer is not None and self.viewer._record_video:
            output_dir = path if path is not None else self.viewer._video_folder
            output_path = os.path.join(output_dir, f"recording_{self.model_name}.mp4")
            if os.path.exists(output_path):
                for i in range(100):
                    output_path = os.path.join(output_dir, f"recording_{self.model_name}_{i:02d}.mp4")
                    if not os.path.exists(output_path):
                        break
            self.viewer.generate_video(output_filename=output_path, fps=self.fps, keep_frames=keep_frames)


###
# Main function
###


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DR Legs simulation example")
    parser.add_argument("--device", type=str, help="The compute device to use")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=False, help="Run in headless mode")
    parser.add_argument("--num-worlds", type=int, default=1, help="Number of worlds to simulate in parallel")
    parser.add_argument("--num-steps", type=int, default=200, help="Number of steps for headless mode")
    parser.add_argument(
        "--joint-dynamics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enables joint dynamics",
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
        default="async",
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
        "--linear-solver-maxiter", default=0, type=int, help="Max number of iterations for iterative linear solvers"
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
        joint_dynamics=args.joint_dynamics,
        num_worlds=args.num_worlds,
        linear_solver=args.linear_solver,
        linear_solver_maxiter=args.linear_solver_maxiter,
        avoid_graph_conditionals=args.avoid_graph_conditionals,
        max_steps=args.num_steps,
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
        OUTPUT_PLOT_PATH = os.path.join(get_examples_output_path(), "ragdoll")
        os.makedirs(OUTPUT_PLOT_PATH, exist_ok=True)
        example.plot(path=OUTPUT_PLOT_PATH, show=args.show_plots)
