"""How far the driver's antialiasing is from the exact area of a triangle in
each pixel: the area by polygon clipping, which owes the renderer nothing."""

import numpy as np

from manimcanvas.web.geometry import SURFACE_DTYPE, parse_geometry_message
from tests.phase_a.generated_geometry import serialize_generated_frame
from tests.phase_a.triangle_scene import TriangleDraw, TriangleFrame


# Name, supersample, MSAA samples. The last is what both drivers draw with.
POLICIES = (("msaa4", 1, 4), ("ss2", 2, 1), ("ss2_msaa4", 2, 4))


def exact_triangle_coverage(triangle, size):
    """Area of each unit pixel intersecting a triangle, via convex clipping."""
    output = np.zeros((size[1], size[0]))
    for y in range(size[1]):
        for x in range(size[0]):
            polygon = list(np.asarray(triangle, dtype=float))
            for axis, edge, sign in ((0, x, 1), (0, x + 1, -1), (1, y, 1), (1, y + 1, -1)):
                clipped = []
                if not polygon:
                    break
                for a, b in zip(polygon, [*polygon[1:], polygon[0]]):
                    da, db = sign * (a[axis] - edge), sign * (b[axis] - edge)
                    if da >= 0:
                        clipped.append(a)
                    if (da >= 0) != (db >= 0):
                        clipped.append(a + da / (da - db) * (b - a))
                polygon = clipped
            if polygon:
                points = np.asarray(polygon)
                following = np.roll(points, -1, axis=0)
                output[y, x] = abs(np.sum(points[:, 0] * following[:, 1]
                                          - points[:, 1] * following[:, 0])) / 2
    return output


def area_control(renderer):
    size = (64, 40)
    camera = {"view": np.eye(4).reshape(-1).tolist(), "frame_rescale_factors": [1, 1, 0],
              "camera_position": [0, 0, 10], "light_position": [0, 0, 10]}
    result = {name: [] for name, _, _ in POLICIES}
    for shift in (0., .17, .39, .71):
        pixels = np.array([[13.2, 7.15], [48.7, 15.43], [20.6, 30.81]]) + [shift, .31 * shift]
        vertices = np.zeros(3, dtype=SURFACE_DTYPE)
        vertices["point"][:, :2] = (pixels / size * 2 - 1) * [1, -1]
        vertices["d_normal_point"] = vertices["point"] + [0, 0, .001]
        vertices["rgba"] = 1
        # Match the actual float32 positions consumed by the rasterizer.
        pixels = (vertices["point"][:, :2].astype(float) * [1, -1] + 1) * size / 2
        coverage = exact_triangle_coverage(pixels, size)
        frame = TriangleFrame(size, (0, 0, 0, 0), 4,
                              [TriangleDraw("surface", vertices, camera, count=3)])
        header, raw = parse_geometry_message(serialize_generated_frame(frame, camera))
        for name, scale, samples in POLICIES:
            header.update(supersample=scale, samples=samples)
            alpha = np.asarray(renderer.render(header, raw), dtype=float)[..., 3] / 255
            error = abs(alpha - coverage)
            result[name].append({"shift_pixels": shift, "rms_coverage_error": float(np.sqrt(np.mean(error ** 2))),
                                 "mean_coverage_error": float(error.mean()), "max_coverage_error": float(error.max())})
    return result
