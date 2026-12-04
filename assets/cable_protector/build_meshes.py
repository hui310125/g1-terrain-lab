"""Rebuild original, metre-scale visual geometry with the Python standard library."""
from math import cos, sin, radians
from pathlib import Path


class Mesh:
    def __init__(self):
        self.vertices = []
        self.faces = []

    def prism(self, bottom, top):
        """Rings are counterclockwise seen from the outside of the top cap."""
        start = len(self.vertices) + 1
        n = len(bottom)
        self.vertices.extend(bottom + top)
        for i in range(1, n - 1):
            self.faces.extend([(start, start+i+1, start+i),
                               (start+n, start+n+i, start+n+i+1)])
        for i in range(n):
            j = (i+1) % n
            self.faces.extend([(start+i, start+j, start+n+j),
                               (start+i, start+n+j, start+n+i)])

    def extrude_y(self, profile, half_length):
        self.prism([(x, half_length, z) for x, z in profile],
                   [(x, -half_length, z) for x, z in profile])

    def write(self, name):
        with Path(__file__).with_name(name).open("w", encoding="ascii", newline="\n") as out:
            out.write("# Project-authored visual mesh. Units: metres. Up: +Z.\n")
            for v in self.vertices:
                out.write("v %.7f %.7f %.7f\n" % v)
            for face in self.faces:
                out.write("f %d %d %d\n" % face)


def build():
    housing, lid, tread = Mesh(), Mesh(), Mesh()
    # Section is open at both Y ends. Webs and a bottom skin form five cable channels.
    half_length = .350
    housing.extrude_y([(-.348, 0), (.348, 0), (.336, .005), (-.336, .005)], half_length)
    shoulder = [(.171, .005), (.336, .005), (.275, .036), (.185, .080), (.171, .082)]
    housing.extrude_y(shoulder, half_length)
    housing.extrude_y([(-x, z) for x, z in reversed(shoulder)], half_length)
    widths = [.061, .062, .060, .062, .061]
    heights = [.059, .065, .063, .065, .059]
    web = (.342-sum(widths)) / 4
    x = -.171
    for i, (width, height) in enumerate(zip(widths, heights)):
        edge = x + width
        housing.extrude_y([(x, .005+height), (edge, .005+height),
                           (edge, .074), (x, .074)], half_length)
        if i < 4:
            housing.extrude_y([(edge, .005), (edge+web, .005),
                               (edge+web, .074), (edge, .074)], half_length)
        x = edge + web
    lid.extrude_y([(-.178, .074), (.178, .074), (.178, .082), (.172, .085),
                   (-.172, .085), (-.178, .082)], .3475)
    # Individually bevelled lozenges are raised 2 mm on the lid.
    for row in range(21):
        for col in range(8):
            x = (col - 3.5)*.041
            y = (row - 10)*.032
            a = radians(35 if (row+col) % 2 else -35)
            ring = [(-.013, 0), (-.009, -.0028), (.009, -.0028), (.013, 0),
                    (.009, .0028), (-.009, .0028)]
            def points(scale, z):
                return [(x+scale*(u*cos(a)-v*sin(a)), y+scale*(u*sin(a)+v*cos(a)), z)
                        for u, v in ring]
            tread.prism(points(1, .085), points(.84, .087))
    housing.write("housing.obj")
    lid.write("lid.obj")
    tread.write("tread.obj")


if __name__ == "__main__":
    build()
