"""Exercise event handling without opening a window or sending OS input."""
import unittest
from unittest.mock import patch
import glfw
from interface import Interface


class InterfaceEventTests(unittest.TestCase):
    def test_hold_reset_and_focus_clear_pending_input(self):
        ui = Interface.__new__(Interface)
        for event in ('hold', 'reset', 'focus'):
            ui.active = True
            ui.keys = {'W'}
            ui.scroll_delta = 5.
            ui.reset_requested = False
            with patch('interface.glfw.get_key_name', return_value=None):
                if event == 'focus':
                    ui.on_focus(None, False)
                else:
                    key = glfw.KEY_SPACE if event == 'hold' else glfw.KEY_R
                    ui.on_key(None, key, 0, glfw.PRESS, 0)
            self.assertFalse(ui.active)
            self.assertFalse(ui.keys)
            self.assertEqual(ui.scroll_delta, 0)
            self.assertEqual(ui.reset_requested, event == 'reset')

    def test_missing_models_cannot_enable_assistance(self):
        ui = Interface.__new__(Interface)
        ui.keys = set()
        ui.assistance = ui.policy_available = False
        with patch('interface.glfw.get_key_name', return_value='b'):
            ui.on_key(None, glfw.KEY_B, 0, glfw.PRESS, 0)
            self.assertFalse(ui.assistance)
            ui.policy_available = True
            ui.on_key(None, glfw.KEY_B, 0, glfw.PRESS, 0)
            self.assertTrue(ui.assistance)


if __name__ == '__main__':
    unittest.main()
