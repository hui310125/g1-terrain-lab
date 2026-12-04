"""Verify the assembled contact surface independently of the external visual meshes."""
import unittest
from dataclasses import replace

import mujoco
import numpy as np

from protector import ASSET, Protector
from walk import Course, Passage


class ProtectorTest(unittest.TestCase):
    def test_module_attaches_by_name(self):
        wrapper = """<mujoco><asset><model name="bridge" file="assets/cable_protector/module.xml"/></asset>
          <worldbody><frame pos="1 2 0"><attach model="bridge" body="cable_protector"
          prefix="east_"/></frame></worldbody></mujoco>"""
        files = {f"assets/cable_protector/{p.name}": p.read_bytes()
                 for p in ASSET.iterdir() if p.suffix in (".xml", ".obj")}
        m = mujoco.MjModel.from_xml_string(wrapper, files)
        self.assertEqual(m.ngeom, 4)
        self.assertEqual(m.geom("east_protector_contact").group[0], 3)
        self.assertEqual(np.count_nonzero(m.geom_contype), 1)

    def test_course_collision_profile(self):
        groups = np.array([0, 0, 0, 1, 0, 0], np.uint8)
        for height in (.040, .080, .087):
            for profile in ("ramp", "step"):
                with self.subTest(height=height, profile=profile):
                    task = Passage(Protector(profile, height))
                    m = task.model
                    d = task.reset(replace(Course.sample(2000), height=height))
                    center = m.body("sill").pos[0]
                    geom = m.geom("protector_contact")
                    self.assertAlmostEqual(geom.friction[0], .85)
                    for x, y, fraction in [(0, 0, 1), (-.264, .35, .5), (.264, -.35, .5),
                                            (0, 1.749, 1), (0, 1.751, None), (.349, 0, None)]:
                        hit = np.array([-1], dtype=np.int32)
                        distance = mujoco.mj_ray(m, d, [center+x, y, 1.], [0., 0., -1.],
                                                  groups, True, -1, hit)
                        if fraction is None:
                            self.assertLess(distance, 0.)
                        else:
                            self.assertEqual(hit[0], geom.id)
                            expected = height if profile == "step" else height*fraction
                            self.assertAlmostEqual(1.-distance, expected, places=5)


if __name__ == "__main__":
    unittest.main()
