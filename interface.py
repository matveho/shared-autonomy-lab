"""One window, one thread: input events, MuJoCo rendering, and numerical overlay."""
import glfw
import mujoco
import numpy as np


class Interface:
    def __init__(self, environment):
        if not glfw.init():
            raise RuntimeError("Could not initialize the display. A desktop with OpenGL is required.")
        self.window = glfw.create_window(1280, 820, "Shared Autonomy Lab - student", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not create an OpenGL window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.keys = set()
        self.active = False
        self.assistance = False
        self.policy_available = False
        self.reset_requested = False
        self.camera_index = 0
        self.scroll_delta = 0.0
        self.show_vectors = True
        self.requested_alpha = 0.30
        self.override_enabled = True
        self.mode = "fixed"
        self.demo_visible = False
        self.message = "Blue: human | Purple: policy | Orange: combined | twist: m/s, rad/s"
        self.input_help = "W/S X | A/D Y | E/Q Z | I/K roll | J/L pitch | U/O yaw"
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_window_focus_callback(self.window, self.on_focus)
        glfw.set_scroll_callback(self.window, self.on_scroll)
        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()
        self.context = None
        self.attach(environment)

    def attach(self, environment):
        if self.context is not None:
            self.context.free()
        self.scene = mujoco.MjvScene(environment.model, maxgeom=3000)
        self.context = mujoco.MjrContext(environment.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.set_camera(environment)

    def set_camera(self, environment):
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = environment.data.site_xpos[environment.hole_entry_site_id]
        axis = environment.data.site_xmat[environment.hole_entry_site_id].reshape(3, 3)[:, 2]
        heading = np.degrees(np.arctan2(axis[1], axis[0])) + 180
        views = ((heading - 35, -35, 0.70), (heading, -5, 0.45), (135, -25, 1.25))
        self.camera.azimuth, self.camera.elevation, self.camera.distance = views[self.camera_index]

    def on_key(self, window, key, scan, action, mods):
        name = glfw.get_key_name(key, scan)
        if name:
            if action in (glfw.PRESS, glfw.REPEAT):
                self.keys.add(name.upper())
            elif action == glfw.RELEASE:
                self.keys.discard(name.upper())
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE:
            self.active = False
            self.keys.clear()
            self.scroll_delta = 0.0
        elif key == glfw.KEY_ENTER:
            self.active = True
        elif key == glfw.KEY_R:
            self.reset_requested = True
            self.active = False
            self.keys.clear()
            self.scroll_delta = 0.0
        elif key == glfw.KEY_B and self.policy_available:
            self.assistance = not self.assistance
        elif key == glfw.KEY_V:
            self.show_vectors = not self.show_vectors
        elif key == glfw.KEY_C:
            self.camera_index = (self.camera_index + 1) % 3

    def on_focus(self, window, focused):
        if not focused:
            self.active = False
            self.keys.clear()
            self.scroll_delta = 0.0

    def on_scroll(self, window, dx, dy):
        self.scroll_delta += dy

    def poll(self):
        glfw.poll_events()
        return not glfw.window_should_close(self.window)

    def update(self, environment, observation, human, policy, command, uncertainty, status, telemetry=None):
        self.set_camera(environment)
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:
            return
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(environment.model, environment.data, self.options, None,
                              self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        if self.show_vectors:
            add_velocity_vectors(self.scene, environment.data.site_xpos[environment.peg_tip_site_id],
                                 human, policy, command)
        mujoco.mjr_render(viewport, self.scene, self.context)
        fmt = lambda x: np.array2string(np.asarray(x), precision=3, suppress_small=True)
        telemetry = telemetry or {}
        def measurement(value):
            if value is None:
                return "unavailable"
            if isinstance(value, (list, tuple)):
                return " / ".join(measurement(item) for item in value)
            return f"{value:.3f}"
        override = telemetry.get('override')
        labels = "State / mode\nAssistance\nHuman twist\nPolicy twist\nCombined twist\nHuman speed lin / ang\nPolicy speed lin / ang\nCosine lin / ang\nRequested alpha\nEffective alpha\nOperator override\nDistance to hole (m)"
        values = "\n".join((status + " / " + self.mode, "ON" if self.assistance else "OFF",
            fmt(human), "unavailable" if policy is None else fmt(policy), fmt(command),
            measurement(telemetry.get('human_magnitudes')), measurement(telemetry.get('policy_magnitudes')),
            measurement(telemetry.get('cosine')), measurement(telemetry.get('requested_alpha')),
            measurement(telemetry.get('effective_alpha')),
            "disabled" if not self.override_enabled else "unavailable" if override is None else "ACTIVE" if override else "ready",
            f"{np.linalg.norm(observation.peg_pos-observation.hole_pos):.3f}"))
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           viewport, labels, values, self.context)
        controls = "Enter start | Space hold | R reset | B assist | C camera | V vectors | Esc quit\n" + self.input_help + "\nBlue: human | Purple: policy | Orange: combined | twist: m/s, rad/s\n" + self.message
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                           viewport, controls, "", self.context)
        glfw.swap_buffers(self.window)

    def close(self):
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()


VECTOR_SCALE = 2.0  # metres of arrow per m/s; identical for all three commands
VECTOR_COLORS = ((0.15, 0.45, 1.0, 1.0), (0.65, 0.25, 0.95, 1.0), (1.0, 0.45, 0.05, 1.0))


def add_velocity_vectors(scene, tip, human, policy, combined):
    """Append visual-only arrows. This never changes the physical simulation."""
    for vector, color in zip((human, policy, combined), VECTOR_COLORS):
        if vector is None:
            continue
        linear = np.asarray(vector, dtype=float)[:3]
        if not np.isfinite(linear).all() or not np.any(linear):
            continue
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                           np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .003,
                             np.asarray(tip, dtype=float), np.asarray(tip)+VECTOR_SCALE*linear)
        scene.ngeom += 1
