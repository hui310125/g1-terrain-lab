"""Render the standalone MJCF twice from the same camera, once for each geometry layer."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
from PIL import Image, ImageDraw, ImageFont


def render(output):
    root = Path(__file__).resolve().parent
    scene = ET.parse(root/"module.xml").getroot()
    ET.SubElement(scene.find("asset"), "texture", type="skybox", builtin="flat", rgb1=".80 .85 .87",
                  width="64", height="384")
    visual = ET.SubElement(scene, "visual")
    ET.SubElement(visual, "global", offwidth="760", offheight="410")
    ET.SubElement(visual, "headlight", ambient=".4 .4 .4", diffuse=".55 .55 .55")
    world = scene.find("worldbody")
    ET.SubElement(world, "light", pos="-1 -1 2", dir=".4 .4 -1", directional="true")
    ET.SubElement(world, "geom", type="plane", size="5 5 .04", pos="0 0 -.002",
                  rgba=".66 .70 .72 1", contype="0", conaffinity="0")
    files = {p.name: p.read_bytes() for p in root.glob("*.obj")}
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), files)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, .043]
    cam.distance, cam.elevation, cam.azimuth = 1.13, -27, 60
    canvas = Image.new("RGB", (1520, 490), "#edf1f0")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default(size=28)
    with mujoco.Renderer(model, height=410, width=760) as renderer:
        for i, label in enumerate(["Visual mesh", "Collision hull"]):
            option = mujoco.MjvOption()
            option.geomgroup[2] = int(i == 0)
            option.geomgroup[3] = int(i == 1)
            renderer.update_scene(data, camera=cam, scene_option=option)
            canvas.paste(Image.fromarray(renderer.render()), (760*i, 62))
            draw.text((760*i+24, 15), label, font=font, fill="#192c33")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
