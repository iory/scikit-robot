import importlib.util
import unittest

import numpy as np
from PIL import Image
import trimesh

from skrobot.utils.mesh import auto_simplify_quadric_decimation_with_texture_preservation  # NOQA
from skrobot.utils.mesh import create_texture_from_vertex_colors
from skrobot.utils.mesh import create_vertex_colors_from_texture
from skrobot.utils.mesh import split_mesh_by_face_color


class TestSplitMeshByFaceColorNormals(unittest.TestCase):
    """Splitting by colour must not throw away the file's vertex normals.

    ``submesh`` builds fresh meshes, so normals loaded from the mesh file are
    dropped and later re-derived by averaging adjacent faces -- which rounds
    off exactly the hard edges the file was recording.
    """

    def _two_colour_box(self):
        mesh = trimesh.creation.box()
        colors = np.zeros((len(mesh.faces), 4), dtype=np.uint8)
        colors[:, 3] = 255
        colors[: len(mesh.faces) // 2, 0] = 255
        colors[len(mesh.faces) // 2:, 1] = 255
        mesh.visual.face_colors = colors
        return mesh

    def test_authored_normals_survive_the_split(self):
        mesh = self._two_colour_box()
        # Something no averaging would ever produce, so we can tell whether
        # the array came from us or was recomputed.
        authored = np.tile([0.0, 0.0, 1.0], (len(mesh.vertices), 1))
        mesh.vertex_normals = authored

        submeshes = split_mesh_by_face_color(mesh)

        self.assertGreater(len(submeshes), 1)
        for submesh in submeshes:
            self.assertIn('vertex_normals', submesh._cache.cache)
            np.testing.assert_allclose(
                np.asarray(submesh.vertex_normals),
                np.tile([0.0, 0.0, 1.0], (len(submesh.vertices), 1)),
                atol=1e-9)

    def test_normals_follow_their_own_vertices(self):
        """Each submesh keeps only its own vertices, so the normals have to be
        re-indexed the same way rather than merely sliced."""
        mesh = self._two_colour_box()
        # A distinct normal per vertex, so a wrong mapping cannot pass.
        authored = np.zeros((len(mesh.vertices), 3))
        authored[:, 0] = 1.0
        authored[:, 1] = np.arange(len(mesh.vertices))
        authored /= np.linalg.norm(authored, axis=1)[:, None]
        mesh.vertex_normals = authored

        # A box has eight distinct corners, so each submesh vertex maps back
        # to exactly one original -- no need to assume the grouping order.
        for submesh in split_mesh_by_face_color(mesh):
            got = np.asarray(submesh.vertex_normals)
            for vertex, normal in zip(np.asarray(submesh.vertices), got):
                source = np.argmin(
                    np.linalg.norm(np.asarray(mesh.vertices) - vertex, axis=1))
                np.testing.assert_allclose(
                    normal, authored[source], atol=1e-9)

    def test_a_mesh_without_authored_normals_is_untouched(self):
        mesh = self._two_colour_box()
        submeshes = split_mesh_by_face_color(mesh)
        self.assertGreater(len(submeshes), 1)
        for submesh in submeshes:
            self.assertNotIn('vertex_normals', submesh._cache.cache)


class TestTextureVertexColors(unittest.TestCase):

    vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    faces = [[0, 1, 2], [0, 2, 3]]

    def test_colors_are_read_at_the_uv_of_each_vertex(self):
        # The corners of the image, from the top left to the bottom right.
        image = Image.fromarray(np.array(
            [[[255, 0, 0], [0, 255, 0]],
             [[0, 0, 255], [255, 255, 0]]], dtype=np.uint8))
        materials = [
            trimesh.visual.material.SimpleMaterial(image=image),
            trimesh.visual.material.PBRMaterial(baseColorTexture=image)]
        for material in materials:
            with self.subTest(material=type(material).__name__):
                mesh = trimesh.Trimesh(
                    self.vertices, self.faces, process=False)
                mesh.visual = trimesh.visual.TextureVisuals(
                    uv=np.array(self.vertices, dtype=float)[:, :2],
                    material=material)
                # v = 0 is the bottom of the image.
                np.testing.assert_allclose(
                    create_vertex_colors_from_texture(mesh),
                    [[0, 0, 1], [1, 1, 0], [0, 1, 0], [1, 0, 0]])

    def test_colors_match_trimesh(self):
        image = Image.fromarray(np.arange(
            0, 240, 5, dtype=np.uint8).reshape(4, 4, 3))
        uv = np.array(self.vertices, dtype=float)[:, :2]
        for mode in ['RGB', 'RGBA', 'P', 'L', 'LA']:
            for scale, offset in [(1, 0), (2.3, 0), (1, -0.4)]:
                with self.subTest(mode=mode, scale=scale, offset=offset):
                    mesh = trimesh.Trimesh(
                        self.vertices, self.faces, process=False)
                    mesh.visual = trimesh.visual.TextureVisuals(
                        uv=uv * scale + offset,
                        material=trimesh.visual.material.PBRMaterial(
                            baseColorTexture=image.convert(mode)))
                    np.testing.assert_allclose(
                        create_vertex_colors_from_texture(mesh),
                        mesh.visual.to_color().vertex_colors[:, :3] / 255.0)

    @unittest.skipUnless(
        importlib.util.find_spec('open3d'), 'open3d is not installed')
    def test_a_simplified_mesh_can_be_simplified_again(self):
        mesh = trimesh.creation.uv_sphere(radius=1, count=[32, 32])
        area = mesh.area
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=(mesh.vertices[:, :2] + 1) / 2,
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.new('RGB', (4, 4), (255, 0, 0))))
        for n_faces in [800, 300]:
            mesh, = auto_simplify_quadric_decimation_with_texture_preservation(
                mesh, n_faces)
            self.assertGreater(mesh.area, 0.9 * area)

    def test_texture_keeps_the_color_of_each_corner(self):
        colors = np.array([[255, 0, 0, 255], [0, 255, 0, 255],
                           [0, 0, 255, 255], [255, 255, 0, 255]],
                          dtype=np.uint8)
        mesh = trimesh.Trimesh(
            self.vertices, self.faces, vertex_colors=colors, process=False)
        textured = create_texture_from_vertex_colors(mesh)

        self.assertEqual(len(textured.visual.uv), len(textured.vertices))
        np.testing.assert_allclose(textured.triangles, mesh.triangles)
        expected = colors[np.ravel(self.faces)]
        np.testing.assert_array_equal(
            textured.visual.to_color().vertex_colors, expected)
        np.testing.assert_allclose(
            create_vertex_colors_from_texture(textured),
            expected[:, :3] / 255.0)


if __name__ == '__main__':
    unittest.main()
