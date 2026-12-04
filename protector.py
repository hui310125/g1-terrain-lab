"""Fit the closed cable protector to the course and observe physical foot contact."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

ASSET = Path(__file__).resolve().parent / "assets" / "cable_protector"


@dataclass(frozen=True)
class Protector:
    profile: str
    height: float

    def install(self, scene_xml, files):
        if self.profile not in ("ramp", "step") or self.height <= 0:
            raise ValueError("Choose ramp or step and a positive height in metres.")
        scene = ET.fromstring(scene_xml)
        fixture = scene.find("./worldbody/body[@name='sill']")
        fixture.remove(fixture.find("geom[@name='threshold']"))
        position = fixture.get("pos").split()
        fixture.set("pos", " ".join(position[:2] + ["0"]))
        module = ET.parse(ASSET/"module.xml")
        hull = module.find("./asset/mesh[@name='cp_hull']")
        vertices = np.fromstring(hull.get("vertex"), sep=" ").reshape(-1, 3)
        width, length, nominal_height = np.ptp(vertices, axis=0)
        vertical_scale = self.height / nominal_height
        top = vertices[:, 2] > 0
        vertices[:, 2] *= vertical_scale
        if self.profile == "step":
            vertices[top, 0] = np.sign(vertices[top, 0]) * width / 2
        # Five visible modules use a continuous hull so internal seams cannot catch a foot.
        vertices[:, 1] *= 5
        hull.set("vertex", " ".join(f"{v:.9g}" for v in vertices.ravel()))
        for mesh in module.findall("./asset/mesh"):
            if mesh.get("file"):
                name = mesh.get("file")
                files[name] = (ASSET/name).read_bytes()
                mesh.set("scale", f"1 1 {vertical_scale:.12g}")
            scene.find("asset").append(mesh)
        for geom in module.findall("./worldbody/body/geom"):
            if geom.get("mesh") == "cp_hull":
                fixture.append(geom)
                continue
            for i in range(5):
                part = deepcopy(geom)
                part.set("name", f"cp_{geom.get('name')}_{i}")
                y = (i-2)*length
                part.set("pos", f"0 {y:.8f} 0")
                if self.profile == "step" and geom.get("name") == "housing":
                    part.attrib.pop("mesh")
                    part.set("type", "box")
                    part.set("size", f"{width/2} {length/2} {self.height/2}")
                    part.set("pos", f"0 {y:.8f} {self.height/2}")
                elif self.profile == "step":
                    # The rectangular control uses a plain flat top.
                    continue
                fixture.append(part)
        return ET.tostring(scene, encoding="unicode")


class ContactTrace:
    def __init__(self, model, profile, keep_path=False):
        self.obstacle = model.geom("protector_contact").id
        self.pelvis = model.body("pelvis").id
        self.feet = {}
        self.toes = {}
        for side in ("left", "right"):
            bid = model.body(side+"_ankle_roll_link").id
            pads = np.flatnonzero((model.geom_bodyid == bid) &
                                  (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
            self.toes[side] = [i for i in pads if model.geom_pos[i, 0] > 0]
            for i in pads:
                self.feet[i] = side + ("_toe" if i in self.toes[side] else "_heel")
        self.profile = profile
        self.first = dict(first_contact_s=None, first_pad="", first_face="", contact_x_m=None,
                          contact_y_m=None, contact_z_m=None, normal_z_abs=None)
        self.first_tilt15_s = None
        self.force = np.zeros(6)
        self.steps = 0
        self.path = [] if keep_path else None

    def observe(self, m, d):
        # mj_step leaves contact, geom_xpos and xmat at the start of the integrated step.
        t = round(float(d.time - m.opt.timestep), 6)
        tilt = float(np.degrees(np.arccos(np.clip(d.xmat[self.pelvis, 8], -1, 1))))
        if self.first_tilt15_s is None and tilt >= 15:
            self.first_tilt15_s = t
        if self.first["first_contact_s"] is None:
            candidates = []
            for i in np.flatnonzero((d.contact.geom[:d.ncon] == self.obstacle).any(axis=1)):
                con = d.contact[i]
                a, b = con.geom
                pad = self.feet.get(b if a == self.obstacle else a)
                if pad is None or con.efc_address < 0:
                    continue
                mujoco.mj_contactForce(m, d, i, self.force)
                if self.force[0] > 0:
                    candidates.append((self.force[0], pad, con.pos.copy(), abs(con.frame[2])))
            if candidates:
                _, pad, pos, nz = max(candidates, key=lambda hit: hit[0])
                if nz > .99:
                    face = "horizontal"
                elif nz < .05:
                    face = "vertical"
                else:
                    face = "incline_or_edge" if self.profile == "ramp" else "edge"
                self.first.update(first_contact_s=t, first_pad=pad, first_face=face,
                                  contact_x_m=float(pos[0]), contact_y_m=float(pos[1]),
                                  contact_z_m=float(pos[2]), normal_z_abs=float(nz))
        if self.path is not None and self.steps % 10 == 0:
            sample = dict(time_s=t, pelvis_x_m=d.xpos[self.pelvis, 0], tilt_deg=tilt)
            for side, ids in self.toes.items():
                # Lowest surface of either of the two spherical forefoot pads.
                sample[side+"_toe_z_m"] = float(np.min(d.geom_xpos[ids, 2] - m.geom_size[ids, 0]))
            self.path.append(sample)
        self.steps += 1
