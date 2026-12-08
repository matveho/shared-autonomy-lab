"""One window, one thread: input events, MuJoCo rendering, and numerical overlay."""
import glfw
import mujoco
import numpy as np


class Interface:
    def __init__(self, environment):
        if not glfw.init():
            raise RuntimeError("Could not initialize the display. A desktop with OpenGL is required.")
        self.window = glfw.create_window(1200, 800, "Shared Autonomy Lab", None, None)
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
        self.message = "Enter: start | Space: hold"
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

    def update(self, environment, observation, human, policy, command, uncertainty, status):
        self.set_camera(environment)
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:
            return
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(environment.model, environment.data, self.options, None,
                              self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(viewport, self.scene, self.context)
        fmt = lambda x: np.array2string(np.asarray(x), precision=3, suppress_small=True)
        labels = "State\nAssistance\nTip xyz (m)\nHole offset/depth (m)\nHuman twist\nPolicy twist\nCombined twist\nUncertainty"
        values = "\n".join((status, "ON" if self.assistance else "OFF", fmt(observation.ee_pos),
            fmt(observation.peg_to_hole_local), fmt(human), "unavailable" if policy is None else fmt(policy),
            fmt(command), "unavailable" if uncertainty is None else f"{uncertainty:.3f}"))
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           viewport, labels, values, self.context)
        controls = "Enter start | Space hold | R reset | B assist | C camera | Esc quit\n" + self.input_help + "\n" + self.message
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                           viewport, controls, "", self.context)
        glfw.swap_buffers(self.window)

    def close(self):
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()
