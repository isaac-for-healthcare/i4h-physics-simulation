# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isaac Lab GL visualizer for this scene, without streaming-camera patches."""
from isaaclab_visualizers.newton.newton_visualizer import NewtonGLVisualizer, NewtonViewerGL


class SceneViewerGL(NewtonViewerGL):
    def _patch_image_logger(self):
        # This scene uses geometry only. Lab's streaming-image patch targets an
        # older ImageLogger.draw() signature than the pinned Newton package.
        # Retain Newton's own image logger; no dependency files are modified.
        pass


class ThreePSMGLVisualizer(NewtonGLVisualizer):
    def _create_viewer(self, runtime_headless, metadata):
        return SceneViewerGL(width=self.cfg.window_width, height=self.cfg.window_height,
                             headless=runtime_headless, metadata=metadata,
                             update_frequency=self.cfg.update_frequency)
