import os
import sys
import tempfile
import unittest
from unittest import mock

from lxml import etree
import numpy as np
import pytest

from skrobot.utils import mesh as mesh_utils
from skrobot.utils import urdf as urdf_utils
from skrobot.utils import urdf_mesh
from skrobot.utils.package import is_package_installed


class TestLoadMeshesNoneGuard(unittest.TestCase):

    def test_raises_file_not_found_with_helpful_message(self):
        with pytest.raises(FileNotFoundError) as excinfo:
            urdf_mesh._load_meshes(None)
        msg = str(excinfo.value)
        # The user has to know the cause and the typical fix.
        assert 'package://' in msg
        assert 'install/setup.bash' in msg or 'ROS_PACKAGE_PATH' in msg


class TestDracoCompressedMeshDetection(unittest.TestCase):
    """A Draco-compressed glTF/GLB must be reported when DracoPy is absent.

    Without DracoPy, trimesh does not raise; it silently returns degenerate
    (all-zero) geometry. The loader must detect the Draco extension up front
    and skip the mesh with a clear warning (returning no meshes) instead of
    returning broken geometry. It must NOT raise: a single Draco mesh would
    otherwise abort the entire URDF load.
    """

    def _make_draco_glb(self, path):
        import json
        import struct
        gltf = {
            'asset': {'version': '2.0'},
            'extensionsUsed': ['KHR_draco_mesh_compression'],
            'extensionsRequired': ['KHR_draco_mesh_compression'],
        }
        json_bytes = json.dumps(gltf).encode('utf-8')
        json_bytes += b' ' * ((4 - len(json_bytes) % 4) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2,
                                12 + 8 + len(json_bytes)))
            f.write(struct.pack('<II', len(json_bytes), 0x4E4F534A))
            f.write(json_bytes)

    def test_gltf_uses_draco_detects_extension(self):
        with tempfile.NamedTemporaryFile(suffix='.glb', delete=False) as tmp:
            path = tmp.name
        try:
            self._make_draco_glb(path)
            self.assertTrue(urdf_mesh._gltf_uses_draco(path))
        finally:
            os.remove(path)

    def test_load_skips_and_warns_when_draco_and_no_dracopy(self):
        with tempfile.NamedTemporaryFile(suffix='.glb', delete=False) as tmp:
            path = tmp.name
        try:
            self._make_draco_glb(path)
            # Reset the one-time hint flag so the verbose hint is emitted.
            urdf_mesh._DRACO_MISSING_HINT_SHOWN = False
            with mock.patch(
                    'skrobot.utils.draco.is_dracopy_available',
                    return_value=False):
                with self.assertLogs(
                        'skrobot.utils.urdf_mesh', level='WARNING') as logs:
                    meshes = urdf_mesh._load_meshes(path)
            # The mesh is skipped (no broken geometry returned) but not raised,
            # so the rest of a URDF can still load.
            self.assertEqual(meshes, [])
            joined = '\n'.join(logs.output)
            assert 'DracoPy' in joined
            assert path in joined
        finally:
            os.remove(path)

    def test_plain_glb_not_flagged_as_draco(self):
        import trimesh
        box = trimesh.creation.box(extents=[1, 1, 1])
        with tempfile.NamedTemporaryFile(suffix='.glb', delete=False) as tmp:
            path = tmp.name
        try:
            box.export(path)
            self.assertFalse(urdf_mesh._gltf_uses_draco(path))
        finally:
            os.remove(path)


class TestStepMeshesLoadUnmerged(unittest.TestCase):
    """STEP meshes must be loaded with one material per primitive.

    trimesh merges a STEP part's primitives by default, which turns a
    multi-coloured part (e.g. a KiCad 0402 resistor: body + terminals) into
    a MultiMaterial that the URDF loader cannot handle.
    """

    def _load_kwargs(self, suffix):
        import trimesh
        box = trimesh.creation.box(extents=[1, 1, 1])
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            path = tmp.name
        try:
            with mock.patch('trimesh.load', return_value=box) as load:
                meshes = urdf_mesh._load_meshes(path)
        finally:
            os.remove(path)
        self.assertEqual(len(meshes), 1)
        return load.call_args.kwargs

    def test_step_is_loaded_without_merging_primitives(self):
        for suffix in ('.step', '.STEP', '.stp'):
            self.assertEqual(self._load_kwargs(suffix),
                             {'merge_primitives': False}, suffix)

    def test_other_formats_keep_default_load_arguments(self):
        for suffix in ('.stl', '.dae', '.glb'):
            self.assertEqual(self._load_kwargs(suffix), {}, suffix)


class TestGetPathWithCacheResolverOrder(unittest.TestCase):
    """get_path_with_cache should respect ROS_VERSION when both resolvers are present."""

    def setUp(self):
        urdf_mesh.get_path_with_cache.cache_clear()
        # Save and clear ROS_VERSION so each test sets it explicitly.
        self._saved_ros_version = os.environ.pop('ROS_VERSION', None)

    def tearDown(self):
        urdf_mesh.get_path_with_cache.cache_clear()
        if self._saved_ros_version is None:
            os.environ.pop('ROS_VERSION', None)
        else:
            os.environ['ROS_VERSION'] = self._saved_ros_version

    def test_ament_is_tried_first_by_default(self):
        with mock.patch.object(urdf_mesh, '_try_ament',
                               return_value='/ament/foo') as ament, \
             mock.patch.object(urdf_mesh, '_try_rospkg',
                               return_value='/rospkg/foo') as rospkg_:
            assert urdf_mesh.get_path_with_cache('foo') == '/ament/foo'
            ament.assert_called_once_with('foo')
            rospkg_.assert_not_called()

    def test_ros_version_2_prefers_ament(self):
        os.environ['ROS_VERSION'] = '2'
        with mock.patch.object(urdf_mesh, '_try_ament',
                               return_value='/ament/foo'), \
             mock.patch.object(urdf_mesh, '_try_rospkg',
                               return_value='/rospkg/foo') as rospkg_:
            assert urdf_mesh.get_path_with_cache('foo') == '/ament/foo'
            rospkg_.assert_not_called()

    def test_ros_version_1_prefers_rospkg(self):
        """Hybrid env where the user explicitly asks for ROS 1 must keep using rospkg."""
        os.environ['ROS_VERSION'] = '1'
        with mock.patch.object(urdf_mesh, '_try_ament',
                               return_value='/ament/foo') as ament, \
             mock.patch.object(urdf_mesh, '_try_rospkg',
                               return_value='/rospkg/foo') as rospkg_:
            assert urdf_mesh.get_path_with_cache('foo') == '/rospkg/foo'
            rospkg_.assert_called_once_with('foo')
            ament.assert_not_called()

    def test_falls_back_when_first_resolver_returns_none(self):
        with mock.patch.object(urdf_mesh, '_try_ament',
                               return_value=None) as ament, \
             mock.patch.object(urdf_mesh, '_try_rospkg',
                               return_value='/rospkg/foo') as rospkg_:
            assert urdf_mesh.get_path_with_cache('foo') == '/rospkg/foo'
            ament.assert_called_once()
            rospkg_.assert_called_once()

    def test_lookup_error_when_both_resolvers_fail(self):
        with mock.patch.object(urdf_mesh, '_try_ament', return_value=None), \
             mock.patch.object(urdf_mesh, '_try_rospkg', return_value=None):
            # rospkg variable still pointing at the real (or None) module is
            # fine — we just need the resolvers to claim "not found".
            with pytest.raises((LookupError, ImportError)):
                urdf_mesh.get_path_with_cache('does_not_exist')

    def test_import_error_when_no_resolver_installed(self):
        with mock.patch.dict(sys.modules,
                             {'ament_index_python': None,
                              'ament_index_python.packages': None}):
            with mock.patch.object(urdf_mesh, 'rospkg', None):
                with pytest.raises(ImportError) as excinfo:
                    urdf_mesh.get_path_with_cache('whatever')
                assert 'ament_index_python' in str(excinfo.value)
                assert 'rospkg' in str(excinfo.value)


class TestResolveFilepathWithoutRospkg(unittest.TestCase):
    """package:// URIs must resolve via ament when rospkg is missing.

    Regression test for the previous ``if rospkg and parsed_url.scheme == 'package':``
    guard which silently skipped the entire package:// branch on rospkg-less
    environments such as ``apt install ros-<distro>-desktop`` without ROS 1.
    """

    def setUp(self):
        urdf_mesh.get_path_with_cache.cache_clear()
        self._saved_ros_version = os.environ.pop('ROS_VERSION', None)

    def tearDown(self):
        urdf_mesh.get_path_with_cache.cache_clear()
        if self._saved_ros_version is None:
            os.environ.pop('ROS_VERSION', None)
        else:
            os.environ['ROS_VERSION'] = self._saved_ros_version

    def test_resolves_via_ament_when_rospkg_missing(self):
        with tempfile.TemporaryDirectory() as pkg_dir:
            mesh_dir = os.path.join(pkg_dir, 'meshes')
            os.makedirs(mesh_dir)
            mesh_path = os.path.join(mesh_dir, 'foo.dae')
            with open(mesh_path, 'w') as f:
                f.write('<dummy/>')

            with mock.patch.object(urdf_mesh, '_try_ament',
                                    return_value=pkg_dir):
                with mock.patch.object(urdf_mesh, 'rospkg', None):
                    result = urdf_mesh.resolve_filepath(
                        '/tmp', 'package://my_pkg/meshes/foo.dae')
            assert result == mesh_path

    def test_falls_back_to_search_up_when_no_ros_installed(self):
        """package:// must resolve via search_up on machines without ROS at all.

        Mirrors the typical scikit-robot data layout under ~/.cache/skrobot/, where a
        downloaded URDF references its sibling meshes via package://<name>/...
        even though no ROS distro is present.
        """
        with tempfile.TemporaryDirectory() as data_root:
            # Layout: <data_root>/pr2_description/{pr2.urdf, meshes/foo.dae}
            pkg_dir = os.path.join(data_root, 'pr2_description')
            mesh_dir = os.path.join(pkg_dir, 'meshes')
            os.makedirs(mesh_dir)
            urdf_path = os.path.join(pkg_dir, 'pr2.urdf')
            mesh_path = os.path.join(mesh_dir, 'foo.dae')
            for p in (urdf_path, mesh_path):
                with open(p, 'w') as f:
                    f.write('<dummy/>')

            with mock.patch.object(urdf_mesh, '_try_ament',
                                    return_value=None), \
                 mock.patch.object(urdf_mesh, '_try_rospkg',
                                    return_value=None), \
                 mock.patch.dict(sys.modules,
                                 {'ament_index_python': None,
                                  'ament_index_python.packages': None}), \
                 mock.patch.object(urdf_mesh, 'rospkg', None):
                # base_path is the URDF's directory; resolver should walk up
                # one level and find sibling 'pr2_description/meshes/foo.dae'.
                result = urdf_mesh.resolve_filepath(
                    pkg_dir, 'package://pr2_description/meshes/foo.dae')
            assert result == mesh_path


class TestGlbExportPreservesMaterialColor(unittest.TestCase):
    """GLB export must keep a material-only color.

    ``TextureVisuals.to_color`` can return a color array whose length does
    not match the vertex count when the mesh has a material color but no UV
    coordinates. The GLB exporter then drops the mismatched colors and the
    mesh becomes the default gray. The exporter must keep the original
    color, which it writes as the material's base color.
    """

    def test_material_color_survives(self):
        import trimesh
        from trimesh.visual.material import PBRMaterial

        color = [72, 169, 84, 255]

        def make_box():
            box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
            box.visual = trimesh.visual.TextureVisuals(
                material=PBRMaterial(baseColorFactor=color))
            return box

        with tempfile.TemporaryDirectory() as tmpdir:
            make_box().export(os.path.join(tmpdir, 'box.dae'))
            mesh = urdf_utils.Mesh(filename='box.dae', meshes=[make_box()])
            with urdf_mesh.export_mesh_format('.glb', overwrite_mesh=True):
                mesh._to_xml(etree.Element('visual'), tmpdir)

            scene = trimesh.load(
                os.path.join(tmpdir, 'box.glb'), process=False)
            geometries = list(scene.geometry.values())
            self.assertEqual(len(geometries), 1)
            geometry = geometries[0]
            np.testing.assert_array_equal(
                geometry.visual.material.baseColorFactor,
                np.array(color, dtype=np.uint8))


class TestColladaMaterialNames(unittest.TestCase):
    """DAE export gives every material a name of its own.

    trimesh names every material ``defaultmaterial``; OGRE (Gazebo) keeps
    materials by name, so two colors in one file could be drawn as one.
    """

    def test_two_colors_two_names(self):
        import trimesh

        boxes = []
        for color, offset in (([255, 0, 0, 255], 0.0), ([0, 0, 255, 255], 0.2)):
            box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
            box.apply_translation((offset, 0, 0))
            box.visual.face_colors = color
            boxes.append(box)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'two.dae')
            urdf_mesh._write_meshes(boxes, path)
            root = etree.parse(path).getroot()
        ns = '{http://www.collada.org/2005/11/COLLADASchema}'
        names = [m.get('name') for m in root.iter(ns + 'material')]
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2)
        self.assertNotIn('defaultmaterial', names)


class TestWriteMeshesRefusesEmptyGeometry(unittest.TestCase):
    """A mesh that did not load is an error, not an empty file.

    A Draco-compressed glTF read without DracoPy is skipped (no meshes) or
    comes back with every vertex at the origin; writing either out used to
    produce a file and a run that looked successful.
    """

    def test_no_meshes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'part.dae')
            with self.assertRaises(ValueError):
                urdf_mesh._write_meshes([], path)
            self.assertFalse(os.path.exists(path))

    def test_collapsed_vertices(self):
        import trimesh

        flat = trimesh.Trimesh(vertices=np.zeros((3, 3)), faces=[[0, 1, 2]],
                               process=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'part.stl')
            with self.assertRaises(ValueError):
                urdf_mesh._write_meshes([flat], path)
            self.assertFalse(os.path.exists(path))


class TestEnvPrefixResolver(unittest.TestCase):
    """_try_env_prefixes resolves package:// from the shell environment alone,
    so a frozen binary (no ament_index_python / rospkg) still finds meshes
    after sourcing a workspace."""

    _VARS = ('AMENT_PREFIX_PATH', 'COLCON_PREFIX_PATH', 'CMAKE_PREFIX_PATH',
             'ROS_PACKAGE_PATH', 'ROS_VERSION')

    def setUp(self):
        urdf_mesh.get_path_with_cache.cache_clear()
        self._saved = {v: os.environ.pop(v, None) for v in self._VARS}
        self._tmp = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        urdf_mesh.get_path_with_cache.cache_clear()
        for v, val in self._saved.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _make_package(self, directory, name):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, 'package.xml'), 'w') as f:
            f.write('<?xml version="1.0"?>\n'
                    '<package><name>{}</name></package>\n'.format(name))
        return directory

    def test_resolves_via_ament_prefix_share_layout(self):
        prefix = os.path.join(self._tmp, 'install')
        share = self._make_package(
            os.path.join(prefix, 'share', 'my_robot'), 'my_robot')
        os.environ['AMENT_PREFIX_PATH'] = prefix
        assert os.path.samefile(
            urdf_mesh._try_env_prefixes('my_robot'), share)

    def test_resolves_via_ros_package_path_direct_child(self):
        src = os.path.join(self._tmp, 'ws', 'src')
        pkg = self._make_package(os.path.join(src, 'my_robot'), 'my_robot')
        os.environ['ROS_PACKAGE_PATH'] = src
        assert os.path.samefile(
            urdf_mesh._try_env_prefixes('my_robot'), pkg)

    def test_resolves_via_ros_package_path_recursive_crawl(self):
        src = os.path.join(self._tmp, 'ws', 'src')
        pkg = self._make_package(
            os.path.join(src, 'nested', 'my_robot'), 'my_robot')
        os.environ['ROS_PACKAGE_PATH'] = src
        assert os.path.samefile(
            urdf_mesh._try_env_prefixes('my_robot'), pkg)

    def test_name_in_manifest_wins_over_directory_name(self):
        # under ROS_PACKAGE_PATH the package.xml <name>, not the folder name,
        # is authoritative (the ament share/<pkg> layout is name-keyed instead)
        src = os.path.join(self._tmp, 'ws', 'src')
        pkg = self._make_package(os.path.join(src, 'pkg_dir'), 'real_name')
        os.environ['ROS_PACKAGE_PATH'] = src
        assert urdf_mesh._try_env_prefixes('pkg_dir') is None
        assert os.path.samefile(
            urdf_mesh._try_env_prefixes('real_name'), pkg)

    def test_returns_none_when_not_found(self):
        os.environ['AMENT_PREFIX_PATH'] = self._tmp
        os.environ['ROS_PACKAGE_PATH'] = self._tmp
        assert urdf_mesh._try_env_prefixes('absent') is None

    def test_malformed_manifest_is_skipped_gracefully(self):
        # a broken package.xml must not raise; the crawl just moves on
        src = os.path.join(self._tmp, 'ws', 'src')
        broken = os.path.join(src, 'broken')
        os.makedirs(broken)
        with open(os.path.join(broken, 'package.xml'), 'w') as f:
            f.write('<package><name>oops')          # unterminated XML
        good = self._make_package(os.path.join(src, 'good'), 'good')
        os.environ['ROS_PACKAGE_PATH'] = src
        assert urdf_mesh._manifest_package_name(broken) is None
        assert urdf_mesh._try_env_prefixes('broken') is None
        assert os.path.samefile(
            urdf_mesh._try_env_prefixes('good'), good)

    def test_get_path_with_cache_falls_back_to_env(self):
        prefix = os.path.join(self._tmp, 'install')
        share = self._make_package(
            os.path.join(prefix, 'share', 'my_robot'), 'my_robot')
        os.environ['AMENT_PREFIX_PATH'] = prefix
        # neither ROS Python resolver available -> env fallback must resolve
        with mock.patch.object(urdf_mesh, '_try_ament', return_value=None), \
             mock.patch.object(urdf_mesh, '_try_rospkg', return_value=None):
            assert os.path.samefile(
                urdf_mesh.get_path_with_cache('my_robot'), share)


class TestConfigureOrigin(unittest.TestCase):

    def test_xyzrpy_6vector(self):
        # xyz + rpy 6-vector -> 4x4 (this path used to overwrite the input
        # with np.eye(4) before reading it and crashed on unpacking)
        from skrobot.coordinates.math import rpy2matrix

        xyz = [1.0, 2.0, 3.0]
        rpy = [0.1, 0.2, 0.3]
        matrix = urdf_utils.configure_origin(list(xyz) + list(rpy))
        self.assertEqual(matrix.shape, (4, 4))
        np.testing.assert_allclose(matrix[:3, 3], xyz)
        np.testing.assert_allclose(matrix[:3, :3], rpy2matrix(*rpy))
        np.testing.assert_allclose(matrix[3], [0, 0, 0, 1])

    def test_none_and_4x4_passthrough(self):
        np.testing.assert_allclose(
            urdf_utils.configure_origin(None), np.eye(4))
        m = np.eye(4)
        m[:3, 3] = [4.0, 5.0, 6.0]
        np.testing.assert_allclose(urdf_utils.configure_origin(m), m)

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError):
            urdf_utils.configure_origin(np.zeros(5))
        with pytest.raises(TypeError):
            urdf_utils.configure_origin('not-a-matrix')


class TestForceVisualMeshOriginToZero(unittest.TestCase):
    """Every element must get its own origin baked into its own vertices.

    ``force_visual_mesh_origin_to_zero`` zeroes an element's ``<origin>``
    and moves the offset into the mesh vertices. One mesh file is commonly
    referenced by several elements with different origins -- a ``<visual>``
    and a ``<collision>`` of one link, or two links sharing a part. Baking
    only the first origin seen for a filename, or transforming a shared
    Trimesh in place, misplaces every other element's geometry.
    """

    URDF_TEMPLATE = """<?xml version="1.0"?>
<robot name="shared_mesh">
  <link name="base_link">
    <visual>
      <origin xyz="1 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="box.stl"/></geometry>
    </visual>
    <collision>
      <origin xyz="0 2 0" rpy="0 0 0"/>
      <geometry><mesh filename="box.stl"/></geometry>
    </collision>
  </link>
  <link name="second_link">
    <visual>
      <origin xyz="0 0 3" rpy="0 0 0"/>
      <geometry><mesh filename="box.stl"/></geometry>
    </visual>
  </link>
  <joint name="fixed_joint" type="fixed">
    <parent link="base_link"/>
    <child link="second_link"/>
  </joint>
</robot>
"""

    def setUp(self):
        import trimesh

        self._tmp = tempfile.mkdtemp()
        box = trimesh.creation.box(extents=[0.2, 0.2, 0.2])
        box.export(os.path.join(self._tmp, 'box.stl'))
        self._urdf_path = os.path.join(self._tmp, 'robot.urdf')
        with open(self._urdf_path, 'w') as f:
            f.write(self.URDF_TEMPLATE)
        urdf_mesh._MESH_CACHE.clear()

    def tearDown(self):
        import shutil

        urdf_mesh._MESH_CACHE.clear()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _load(self):
        with urdf_mesh.force_visual_mesh_origin_to_zero():
            return urdf_utils.URDF.load(self._urdf_path)

    def _assert_baked(self, robot):
        elements = {}
        for link in robot.links:
            for visual in link.visuals:
                elements['visual/' + link.name] = visual
            for collision in link.collisions:
                elements['collision/' + link.name] = collision
        expected = {'visual/base_link': [1.0, 0.0, 0.0],
                    'collision/base_link': [0.0, 2.0, 0.0],
                    'visual/second_link': [0.0, 0.0, 3.0]}
        self.assertEqual(set(elements), set(expected))
        for key, center in expected.items():
            element = elements[key]
            # The origin is zeroed, so the offset has to live in the vertices.
            np.testing.assert_allclose(element.origin, np.eye(4), atol=1e-9)
            vertices = np.vstack(
                [m.vertices for m in element.geometry.meshes])
            np.testing.assert_allclose(
                vertices.mean(axis=0), center, atol=1e-6,
                err_msg='{} geometry is not centered at {}'.format(
                    key, center))

    def test_each_element_keeps_its_own_origin(self):
        self._assert_baked(self._load())

    def test_reloading_the_same_urdf_bakes_again(self):
        # No module-level state may make a later load skip the baking.
        self._load()
        self._assert_baked(self._load())

    def test_shared_trimesh_objects_are_not_transformed_in_place(self):
        # enable_mesh_cache hands the very same Trimesh objects to every
        # element referencing the file.
        with urdf_mesh.enable_mesh_cache():
            self._assert_baked(self._load())


class TestMeshCacheControl(unittest.TestCase):
    """Clearing, bounding and bypassing the process-wide mesh cache."""

    URDF_TEMPLATE = """<?xml version="1.0"?>
<robot name="cached">
  <link name="base_link">
    <visual>
      <geometry><mesh filename="{mesh}"/></geometry>
    </visual>
  </link>
</robot>
"""

    def setUp(self):
        import trimesh

        self._tmp = tempfile.mkdtemp()
        self._urdf_paths = []
        for i in range(3):
            mesh = 'box{}.stl'.format(i)
            trimesh.creation.box(extents=[0.1 * (i + 1)] * 3).export(
                os.path.join(self._tmp, mesh))
            urdf_path = os.path.join(self._tmp, 'robot{}.urdf'.format(i))
            with open(urdf_path, 'w') as f:
                f.write(self.URDF_TEMPLATE.format(mesh=mesh))
            self._urdf_paths.append(urdf_path)
        urdf_mesh.clear_mesh_cache()

    def tearDown(self):
        import shutil

        urdf_mesh.set_mesh_cache_max_size(None)
        urdf_mesh.clear_mesh_cache()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _load(self, i, **kwargs):
        from skrobot.model import RobotModel

        robot = RobotModel()
        robot.load_urdf_file(self._urdf_paths[i], **kwargs)
        return robot

    def test_clear_mesh_cache_empties_it(self):
        self._load(0)
        self._load(1)
        self.assertEqual(urdf_mesh.mesh_cache_size(), 2)
        urdf_mesh.clear_mesh_cache()
        self.assertEqual(urdf_mesh.mesh_cache_size(), 0)

    def test_a_cleared_cache_reads_the_file_again(self):
        first = self._load(0).urdf_robot_model.links[0].visuals[0]
        urdf_mesh.clear_mesh_cache()
        second = self._load(0).urdf_robot_model.links[0].visuals[0]
        self.assertIsNot(first.geometry.meshes[0], second.geometry.meshes[0])

    def test_loading_twice_shares_the_cached_meshes(self):
        first = self._load(0).urdf_robot_model.links[0].visuals[0]
        second = self._load(0).urdf_robot_model.links[0].visuals[0]
        self.assertIs(first.geometry.meshes[0], second.geometry.meshes[0])

    def test_max_size_drops_the_least_recently_used(self):
        urdf_mesh.set_mesh_cache_max_size(2)
        self._load(0)
        self._load(1)
        self._load(0)  # 0 is now the most recently used
        self._load(2)
        self.assertEqual(urdf_mesh.mesh_cache_size(), 2)
        names = [os.path.basename(k) for k in urdf_mesh._MESH_CACHE]
        self.assertEqual(names, ['box0.stl', 'box2.stl'])

    def test_lowering_the_max_size_trims_at_once(self):
        for i in range(3):
            self._load(i)
        urdf_mesh.set_mesh_cache_max_size(1)
        self.assertEqual(urdf_mesh.mesh_cache_size(), 1)
        urdf_mesh.set_mesh_cache_max_size(0)
        self.assertEqual(urdf_mesh.mesh_cache_size(), 0)
        self._load(0)
        self.assertEqual(urdf_mesh.mesh_cache_size(), 0)

    def test_max_size_rejects_negative(self):
        with self.assertRaises(ValueError):
            urdf_mesh.set_mesh_cache_max_size(-1)

    def test_mesh_cache_false_neither_reads_nor_grows_the_cache(self):
        cached = self._load(0).urdf_robot_model.links[0].visuals[0]
        self.assertEqual(urdf_mesh.mesh_cache_size(), 1)
        uncached = self._load(0, mesh_cache=False)
        visual = uncached.urdf_robot_model.links[0].visuals[0]
        self.assertIsNot(visual.geometry.meshes[0], cached.geometry.meshes[0])
        self._load(1, mesh_cache=False)
        self.assertEqual(urdf_mesh.mesh_cache_size(), 1)
        self.assertEqual(len(uncached.link_list), 1)

    def test_from_urdf_passes_mesh_cache(self):
        from skrobot.model import RobotModel

        RobotModel.from_urdf(self._urdf_paths[2], mesh_cache=False)
        self.assertEqual(urdf_mesh.mesh_cache_size(), 0)
        RobotModel.from_urdf(self._urdf_paths[2])
        self.assertEqual(urdf_mesh.mesh_cache_size(), 1)

    def test_public_names_on_skrobot_utils_urdf(self):
        self.assertIs(urdf_utils.clear_mesh_cache,
                      urdf_mesh.clear_mesh_cache)
        self.assertIs(urdf_utils.set_mesh_cache_max_size,
                      urdf_mesh.set_mesh_cache_max_size)
        self.assertIs(urdf_utils.mesh_cache_size, urdf_mesh.mesh_cache_size)


class TestBakeOriginIntoMeshes(unittest.TestCase):
    """The helper behind ``force_visual_mesh_origin_to_zero``."""

    def _geometry(self):
        import trimesh
        mesh = urdf_utils.Mesh(filename='box.stl',
                               meshes=[trimesh.creation.box(
                                   extents=(0.2, 0.2, 0.2))])
        return urdf_utils.Geometry(mesh=mesh)

    def test_an_identity_origin_leaves_the_meshes_shared(self):
        """An identity origin must not even copy: under a mesh cache the
        objects are shared, and copying them costs memory for nothing."""
        geometry = self._geometry()
        before = geometry.mesh.meshes[0]
        urdf_mesh.bake_origin_into_meshes(geometry, np.eye(4))
        self.assertIs(geometry.mesh.meshes[0], before)

    def test_a_real_origin_copies_and_transforms(self):
        geometry = self._geometry()
        before = geometry.mesh.meshes[0]
        origin = np.eye(4)
        origin[:3, 3] = [1.0, 2.0, 3.0]
        urdf_mesh.bake_origin_into_meshes(geometry, origin)
        baked = geometry.mesh.meshes[0]
        self.assertIsNot(baked, before)
        np.testing.assert_allclose(
            baked.bounding_box.centroid, [1.0, 2.0, 3.0], atol=1e-9)
        # the original is left where it was, for whoever else holds it
        np.testing.assert_allclose(
            before.bounding_box.centroid, [0.0, 0.0, 0.0], atol=1e-9)

    def test_a_primitive_geometry_is_left_alone(self):
        """A ``<box>`` has no vertices to bake into; the helper must not
        reach for a mesh that is not there."""
        geometry = urdf_utils.Geometry(box=urdf_utils.Box(size=[1, 1, 1]))
        origin = np.eye(4)
        origin[:3, 3] = [1.0, 0.0, 0.0]
        urdf_mesh.bake_origin_into_meshes(geometry, origin)
        self.assertIsNone(geometry.mesh)


class TestTransformVertexNormals(unittest.TestCase):
    """Normals do not transform like points.

    ``Trimesh.apply_transform`` multiplies them by the matrix directly, which
    only happens to be right for a pure rotation.
    """

    def test_a_rotation_rotates_them(self):
        angle = 0.7
        matrix = np.eye(4)
        matrix[:3, :3] = [[np.cos(angle), -np.sin(angle), 0],
                          [np.sin(angle), np.cos(angle), 0],
                          [0, 0, 1]]
        normals = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        got = mesh_utils._transform_vertex_normals(normals, matrix)
        np.testing.assert_allclose(
            got, [[np.cos(angle), np.sin(angle), 0.0], [0.0, 0.0, 1.0]],
            atol=1e-9)

    def test_a_uniform_scale_leaves_the_direction_alone(self):
        normals = np.array([[0.0, 0.6, 0.8]])
        got = mesh_utils._transform_vertex_normals(normals, np.eye(4) * 25.4)
        np.testing.assert_allclose(got, normals, atol=1e-9)

    def test_a_non_uniform_scale_needs_the_inverse_transpose(self):
        """Squashing z by ten flattens the surface, so a 45 degree normal
        tips *towards* z -- the opposite of what multiplying by the matrix
        does, which would tip it away."""
        matrix = np.diag([1.0, 1.0, 0.1, 1.0])
        normals = np.array([[np.sqrt(0.5), 0.0, np.sqrt(0.5)]])
        got = mesh_utils._transform_vertex_normals(normals, matrix)
        self.assertLess(got[0, 0], normals[0, 0])
        self.assertGreater(got[0, 2], normals[0, 2])
        np.testing.assert_allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-9)
        # it must stay perpendicular to the surface it came from
        tangent = np.array([1.0, 0.0, -1.0]) @ matrix[:3, :3].T
        self.assertAlmostEqual(float(got[0] @ tangent), 0.0, places=9)

    def test_a_mirror_flips_them_back(self):
        """A negative determinant reverses the triangle winding, so the mapped
        normal has to be negated to keep pointing out of the same side."""
        matrix = np.diag([1.0, -1.0, 1.0, 1.0])
        normals = np.array([[0.0, 1.0, 0.0]])
        got = mesh_utils._transform_vertex_normals(normals, matrix)
        np.testing.assert_allclose(got, [[0.0, 1.0, 0.0]], atol=1e-9)

    def test_a_singular_matrix_is_passed_through(self):
        normals = np.array([[0.0, 0.0, 1.0]])
        got = mesh_utils._transform_vertex_normals(normals, np.zeros((4, 4)))
        np.testing.assert_allclose(got, normals, atol=1e-9)


class TestSceneNormalsSurviveLoading(unittest.TestCase):
    """Every step that rebuilds geometry drops trimesh's cache, and that cache
    is where normals read from the file live."""

    def _scene(self, transform=None):
        import trimesh
        mesh = trimesh.creation.box()
        mesh.vertex_normals = np.tile([0.0, 0.0, 1.0], (len(mesh.vertices), 1))
        scene = trimesh.Scene()
        scene.add_geometry(mesh, geom_name='thing', transform=transform)
        scene.units = 'meters'
        return scene

    def test_authored_normals_are_only_reported_when_really_authored(self):
        import trimesh
        plain = trimesh.Scene()
        plain.add_geometry(trimesh.creation.box(), geom_name='thing')
        plain.units = 'meters'
        self.assertEqual(mesh_utils._authored_vertex_normals(plain), {})
        self.assertIn('thing',
                      mesh_utils._authored_vertex_normals(self._scene()))

    def test_they_are_restored_after_a_units_conversion(self):
        scene = self._scene()
        snapshot = mesh_utils._authored_vertex_normals(scene)
        converted = scene.convert_units('inch')
        # convert_units rebuilds the geometry, losing the cache
        self.assertNotIn(
            'vertex_normals',
            list(converted.geometry.values())[0]._cache.cache)
        mesh_utils._restore_vertex_normals(converted, snapshot)
        np.testing.assert_allclose(
            np.asarray(list(converted.geometry.values())[0].vertex_normals),
            snapshot['thing'], atol=1e-9)

    def test_dumping_a_scene_maps_them_through_the_node_transform(self):
        transform = np.eye(4)
        # quarter turn about x, so +z becomes +y, plus a scale
        transform[:3, :3] = np.array([[1.0, 0.0, 0.0],
                                      [0.0, 0.0, -1.0],
                                      [0.0, 1.0, 0.0]]) * 25.4
        meshes = mesh_utils._dump_scene(self._scene(transform))
        self.assertEqual(len(meshes), 1)
        np.testing.assert_allclose(
            np.asarray(meshes[0].vertex_normals),
            np.tile([0.0, -1.0, 0.0], (len(meshes[0].vertices), 1)),
            atol=1e-9)


class TestConfiguredRestoresState(unittest.TestCase):
    """The export settings are module-global, so a block that leaks them
    poisons every later load and export in the same process."""

    def test_a_raising_block_still_restores(self):
        before = dict(urdf_mesh._CONFIGURABLE_VALUES)
        with pytest.raises(RuntimeError):
            with urdf_mesh.export_mesh_format('.stl',
                                               collision_mesh_format='.glb',
                                               target_triangles=100):
                raise RuntimeError('export blew up')
        self.assertEqual(urdf_mesh._CONFIGURABLE_VALUES, before)

    def test_a_raising_scale_or_origin_block_still_restores(self):
        before = dict(urdf_mesh._CONFIGURABLE_VALUES)
        for manager in (urdf_mesh.apply_scale(2.0),
                        urdf_mesh.force_visual_mesh_origin_to_zero(),
                        urdf_mesh.enable_mesh_cache(),
                        urdf_mesh.no_mesh_load_mode()):
            with pytest.raises(RuntimeError):
                with manager:
                    raise RuntimeError('boom')
            self.assertEqual(urdf_mesh._CONFIGURABLE_VALUES, before)

    def test_they_nest(self):
        with urdf_mesh.apply_scale(2.0):
            with urdf_mesh.apply_scale(3.0):
                self.assertEqual(
                    urdf_mesh._CONFIGURABLE_VALUES['scale_factor'], 3.0)
            # the outer block is still running and still means 2.0
            self.assertEqual(
                urdf_mesh._CONFIGURABLE_VALUES['scale_factor'], 2.0)


class TestMeshOutputNaming(unittest.TestCase):
    """An output mesh file may only ever hold geometry that matches it.

    ``force_visual_mesh_origin_to_zero`` gives each element its own baked
    copy of a shared mesh, and the simplification options rewrite every
    mesh of an export. Either way the geometry no longer matches the file
    it was read from, and naming the output after that file alone makes
    elements overwrite each other or destroy the input.
    """

    def _origin(self, xyz):
        origin = np.eye(4)
        origin[:3, 3] = xyz
        return origin

    def test_unbaked_geometry_keeps_the_plain_name(self):
        output_file, urdf_filename = urdf_mesh.resolve_mesh_output_path(
            '/meshes/box.stl', 'box.stl', '.dae', '')
        self.assertEqual(output_file, '/meshes/box.dae')
        self.assertEqual(urdf_filename, 'box.dae')

    def test_a_package_uri_is_rewritten_like_a_path(self):
        _, urdf_filename = urdf_mesh.resolve_mesh_output_path(
            '/share/pkg/meshes/box.stl', 'package://pkg/meshes/box.stl',
            '.dae', '_rleg')
        self.assertEqual(urdf_filename, 'package://pkg/meshes/box_rleg.dae')

    def test_an_element_is_named_after_its_link(self):
        """The whole point of naming a file after the element: the output
        directory says which mesh belongs where."""
        self.assertEqual(
            urdf_mesh.element_output_name('rleg', 'visual', 0, 1), 'rleg')
        self.assertEqual(
            urdf_mesh.element_output_name('rleg', 'collision', 0, 1),
            'rleg_collision')

    def test_several_elements_of_one_link_are_numbered(self):
        self.assertEqual(
            urdf_mesh.element_output_name('rleg', 'visual', 1, 3), 'rleg_1')

    def test_a_link_name_a_filename_cannot_hold_is_replaced(self):
        self.assertEqual(
            urdf_mesh.element_output_name('robot/r leg', 'visual', 0, 1),
            'robot_r_leg')

    def test_two_elements_get_two_files(self):
        first, _ = urdf_mesh.resolve_mesh_output_path(
            '/meshes/leg.stl', 'leg.stl', '.dae', '_rleg')
        second, _ = urdf_mesh.resolve_mesh_output_path(
            '/meshes/leg.stl', 'leg.stl', '.dae', '_lleg')
        self.assertEqual(first, '/meshes/leg_rleg.dae')
        self.assertEqual(second, '/meshes/leg_lleg.dae')

    def test_baking_survives_the_format_staying_the_same(self):
        output_file, _ = urdf_mesh.resolve_mesh_output_path(
            '/meshes/leg.stl', 'leg.stl', '.stl', '_rleg')
        self.assertNotEqual(output_file, '/meshes/leg.stl')

    def test_an_unnamed_element_falls_back_to_its_geometry(self):
        """A Mesh built by hand is not part of a link and has no element
        name; it still may not share a file with a different origin."""
        first = urdf_mesh.mesh_variant_suffix(self._origin([0, 0, 1]), None)
        second = urdf_mesh.mesh_variant_suffix(self._origin([0, 0, 5]), None)
        self.assertTrue(first and second)
        self.assertNotEqual(first, second)

    def test_the_same_origin_is_the_same_geometry(self):
        self.assertEqual(urdf_mesh.geometry_key(self._origin([0, 0, 1])),
                         urdf_mesh.geometry_key(self._origin([0, 0, 1])))

    def test_a_negative_zero_is_the_same_geometry(self):
        """-0.0 and 0.0 are equal but have different bytes; hashing the
        raw bytes would call one origin two geometries."""
        plus, minus = np.eye(4), np.eye(4)
        minus[0, 3] = -0.0
        self.assertEqual(urdf_mesh.geometry_key(plus),
                         urdf_mesh.geometry_key(minus))

    def test_unbaked_geometry_has_no_key(self):
        self.assertEqual(urdf_mesh.geometry_key(None), '')

    def test_processing_only_renames_when_it_would_hit_the_source(self):
        # converting the format already moves the output off the source
        converted, _ = urdf_mesh.resolve_mesh_output_path(
            '/meshes/box.stl', 'box.stl', '.dae', '', '_deadbeef')
        self.assertEqual(converted, '/meshes/box.dae')
        # ... but keeping the format would land on the input file
        kept, _ = urdf_mesh.resolve_mesh_output_path(
            '/meshes/box.stl', 'box.stl', '.stl', '', '_deadbeef')
        self.assertEqual(kept, '/meshes/box_deadbeef.stl')

    def test_an_empty_processing_key_lets_the_source_be_replaced(self):
        # what --overwrite-mesh asks for
        kept, _ = urdf_mesh.resolve_mesh_output_path(
            '/meshes/box.stl', 'box.stl', '.stl', '', '')
        self.assertEqual(kept, '/meshes/box.stl')


class TestClaimMeshOutputPath(unittest.TestCase):
    """Naming a file after an element reads better than naming it after
    the geometry, but two link names can reach one filename.  Nothing may
    come of that except a different filename."""

    def setUp(self):
        urdf_mesh._EXPORTED_MESH_FILES.clear()

    def tearDown(self):
        urdf_mesh._EXPORTED_MESH_FILES.clear()

    def _claim(self, suffix, geometry):
        return urdf_mesh.claim_mesh_output_path(
            '/meshes/leg.stl', 'leg.stl', '.dae', suffix, geometry)

    def test_an_unclaimed_path_is_handed_out_as_is(self):
        output_file, _ = self._claim('_rleg', 'aaaaaaaa')
        self.assertEqual(output_file, '/meshes/leg_rleg.dae')

    def test_the_same_geometry_may_share_the_claimed_path(self):
        first, _ = self._claim('_rleg', 'aaaaaaaa')
        urdf_mesh._EXPORTED_MESH_FILES[os.path.normpath(first)] = (
            'visual', 'aaaaaaaa')
        again, _ = self._claim('_rleg', 'aaaaaaaa')
        self.assertEqual(again, first)

    def test_different_geometry_is_moved_off_the_claimed_path(self):
        first, _ = self._claim('_rleg', 'aaaaaaaa')
        urdf_mesh._EXPORTED_MESH_FILES[os.path.normpath(first)] = (
            'visual', 'aaaaaaaa')
        other, _ = self._claim('_rleg', 'bbbbbbbb')
        self.assertNotEqual(other, first)
        self.assertIn('bbbbbbbb', other)


class TestShouldSkipMeshExport(unittest.TestCase):

    def setUp(self):
        urdf_mesh._EXPORTED_MESH_FILES.clear()
        self._tmp = tempfile.mkdtemp()
        self._existing = os.path.join(self._tmp, 'leg.dae')
        with open(self._existing, 'w') as f:
            f.write('')

    def tearDown(self):
        import shutil

        urdf_mesh._EXPORTED_MESH_FILES.clear()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_an_existing_unbaked_mesh_is_left_alone(self):
        self.assertTrue(
            urdf_mesh._should_skip_mesh_export(self._existing, 'visual', ''))

    def test_baked_geometry_is_always_written(self):
        """The file is named after the element, which says nothing about
        which origin went into it, so an existing one may well be an
        earlier run's."""
        self.assertFalse(
            urdf_mesh._should_skip_mesh_export(
                self._existing, 'visual', 'aaaaaaaa'))

    def test_a_collision_does_not_overwrite_a_visual(self):
        # the collision export concatenates and drops the materials
        urdf_mesh._EXPORTED_MESH_FILES[os.path.normpath(self._existing)] = (
            'visual', '')
        self.assertTrue(
            urdf_mesh._should_skip_mesh_export(
                self._existing, 'collision', ''))

    def test_a_visual_may_upgrade_a_collision(self):
        urdf_mesh._EXPORTED_MESH_FILES[os.path.normpath(self._existing)] = (
            'collision', '')
        self.assertFalse(
            urdf_mesh._should_skip_mesh_export(self._existing, 'visual', ''))


class TestMeshProcessingKey(unittest.TestCase):

    def test_it_is_empty_without_processing(self):
        self.assertEqual(urdf_mesh.mesh_processing_key(), '')

    def test_different_settings_do_not_share_a_file(self):
        with urdf_mesh.export_mesh_format(
                '.stl', simplify_vertex_clustering_voxel_size=0.01):
            coarse = urdf_mesh.mesh_processing_key()
        with urdf_mesh.export_mesh_format(
                '.stl', simplify_vertex_clustering_voxel_size=0.05):
            finer = urdf_mesh.mesh_processing_key()
        self.assertTrue(coarse)
        self.assertNotEqual(coarse, finer)


class TestConvertUrdfMeshesSharedMesh(unittest.TestCase):
    """Saving must keep apart what loading kept apart.

    ``force_visual_mesh_origin_to_zero`` bakes each element's origin into
    its own copy of the mesh. Writing those copies back out under the
    source filename hands every element one file: whichever element is
    written decides the geometry for all of them, and the others end up
    displaced by the difference between their origins.
    """

    URDF_TEMPLATE = """<?xml version="1.0"?>
<robot name="shared_mesh">
  <link name="base_link">
    <visual>
      <origin xyz="0 0 1" rpy="0 0 0"/>
      <geometry><mesh filename="box.stl"/></geometry>
    </visual>
  </link>
  <link name="second_link">
    <visual>
      <origin xyz="0 0 5" rpy="0 0 0"/>
      <geometry><mesh filename="box.stl"/></geometry>
    </visual>
  </link>
  <joint name="fixed_joint" type="fixed">
    <parent link="base_link"/>
    <child link="second_link"/>
  </joint>
</robot>
"""

    def setUp(self):
        import trimesh

        self._tmp = tempfile.mkdtemp()
        trimesh.creation.box(extents=[0.2, 0.2, 0.2]).export(
            os.path.join(self._tmp, 'box.stl'))
        self._urdf_path = os.path.join(self._tmp, 'robot.urdf')
        with open(self._urdf_path, 'w') as f:
            f.write(self.URDF_TEMPLATE)
        urdf_mesh._MESH_CACHE.clear()

    def tearDown(self):
        import shutil

        urdf_mesh._MESH_CACHE.clear()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _convert(self, mesh_format='.dae', **kwargs):
        import trimesh

        output_path = os.path.join(self._tmp, 'converted.urdf')
        urdf_utils.convert_urdf_meshes(
            self._urdf_path, output_path, mesh_format, **kwargs)
        centers = []
        for visual in etree.parse(output_path).getroot().iter('visual'):
            filename = visual.find('geometry/mesh').get('filename')
            mesh = trimesh.load(
                os.path.join(self._tmp, filename), force='mesh')
            centers.append(mesh.bounding_box.centroid[2])
        return centers

    def test_each_element_gets_the_geometry_it_was_given(self):
        np.testing.assert_allclose(
            self._convert(force_zero_visual_origin=True), [1.0, 5.0],
            atol=1e-6)

    def test_overwriting_does_not_make_one_element_win(self):
        np.testing.assert_allclose(
            self._convert(force_zero_visual_origin=True, overwrite_mesh=True),
            [1.0, 5.0], atol=1e-6)

    def test_baking_survives_the_format_staying_the_same(self):
        # Converting .stl to .stl leaves the output path equal to the
        # input path, where an "it already exists" check used to skip the
        # write and leave both elements pointing at unbaked geometry.
        np.testing.assert_allclose(
            self._convert('.stl', force_zero_visual_origin=True), [1.0, 5.0],
            atol=1e-6)

    def test_the_source_mesh_is_left_alone(self):
        import trimesh

        self._convert('.stl', force_zero_visual_origin=True)
        source = trimesh.load(os.path.join(self._tmp, 'box.stl'))
        np.testing.assert_allclose(
            source.bounding_box.centroid, [0.0, 0.0, 0.0], atol=1e-9)

    def test_saving_twice_writes_the_meshes_twice(self):
        """The record of what has already been written belongs to one
        save. A module-global one that nothing resets makes the next save
        skip meshes that are not there yet."""
        first = os.path.join(self._tmp, 'first.urdf')
        urdf_utils.convert_urdf_meshes(
            self._urdf_path, first, '.dae', force_zero_visual_origin=True)
        written = [name for name in os.listdir(self._tmp)
                   if name.endswith('.dae')]
        # one per baked origin
        self.assertEqual(len(written), 2)
        for name in written:
            os.remove(os.path.join(self._tmp, name))

        second = os.path.join(self._tmp, 'second.urdf')
        urdf_utils.convert_urdf_meshes(
            self._urdf_path, second, '.dae', force_zero_visual_origin=True)
        for name in written:
            self.assertTrue(os.path.exists(os.path.join(self._tmp, name)),
                            '{} was not written again'.format(name))

    def test_each_element_is_named_after_the_link_it_belongs_to(self):
        """Reading the output directory has to tell you which mesh is
        which; two hashes would not."""
        output_path = os.path.join(self._tmp, 'converted.urdf')
        urdf_utils.convert_urdf_meshes(
            self._urdf_path, output_path, '.dae',
            force_zero_visual_origin=True)
        filenames = {visual.find('geometry/mesh').get('filename') for visual
                     in etree.parse(output_path).getroot().iter('visual')}
        self.assertEqual(
            filenames, {'box_base_link.dae', 'box_second_link.dae'})

    def test_an_unbaked_shared_mesh_still_shares_one_file(self):
        # Without baking the elements really do have the same geometry;
        # giving each of them a file would be pure duplication.
        output_path = os.path.join(self._tmp, 'converted.urdf')
        urdf_utils.convert_urdf_meshes(self._urdf_path, output_path, '.dae')
        filenames = {visual.find('geometry/mesh').get('filename') for visual
                     in etree.parse(output_path).getroot().iter('visual')}
        self.assertEqual(filenames, {'box.dae'})


@pytest.mark.skipif(
    not is_package_installed('open3d'),
    reason='the simplification this exercises runs through open3d')
class TestConvertUrdfMeshesSimplification(unittest.TestCase):
    """A simplified mesh must reach the file the saved URDF points at."""

    URDF_TEMPLATE = """<?xml version="1.0"?>
<robot name="ball">
  <link name="base_link">
    <visual><geometry><mesh filename="ball.stl"/></geometry></visual>
  </link>
</robot>
"""

    def setUp(self):
        import trimesh

        self._tmp = tempfile.mkdtemp()
        self._source = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
        self._source.export(os.path.join(self._tmp, 'ball.stl'))
        self._urdf_path = os.path.join(self._tmp, 'robot.urdf')
        with open(self._urdf_path, 'w') as f:
            f.write(self.URDF_TEMPLATE)
        urdf_mesh._MESH_CACHE.clear()

    def tearDown(self):
        import shutil

        urdf_mesh._MESH_CACHE.clear()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _faces_of_the_saved_mesh(self, **kwargs):
        import trimesh

        output_path = os.path.join(self._tmp, 'converted.urdf')
        urdf_utils.convert_urdf_meshes(
            self._urdf_path, output_path, '.stl',
            simplify_vertex_clustering_voxel_size=0.05, **kwargs)
        filename = etree.parse(output_path).getroot().find(
            'link/visual/geometry/mesh').get('filename')
        mesh = trimesh.load(os.path.join(self._tmp, filename), force='mesh')
        return len(mesh.faces)

    def test_it_is_written_even_when_the_format_does_not_change(self):
        self.assertLess(self._faces_of_the_saved_mesh(),
                        len(self._source.faces))

    def test_it_does_not_land_on_top_of_its_own_source(self):
        import trimesh

        self._faces_of_the_saved_mesh()
        source = trimesh.load(os.path.join(self._tmp, 'ball.stl'))
        self.assertEqual(len(source.faces), len(self._source.faces))

    def test_overwrite_mesh_asks_for_the_source_to_be_replaced(self):
        import trimesh

        self._faces_of_the_saved_mesh(overwrite_mesh=True)
        source = trimesh.load(os.path.join(self._tmp, 'ball.stl'))
        self.assertLess(len(source.faces), len(self._source.faces))


class TestWriteCollada(unittest.TestCase):
    """A written DAE has to load in Gazebo classic, not only in trimesh."""

    NS = '{http://www.collada.org/2005/11/COLLADASchema}'

    def setUp(self):
        import trimesh

        self._tmp = tempfile.mkdtemp()
        red = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        red.visual.face_colors = [255, 0, 0, 255]
        blue = trimesh.creation.icosphere()
        blue.visual.face_colors = [0, 0, 255, 255]
        self._meshes = [red, blue]
        self._path = os.path.join(self._tmp, 'two.dae')
        urdf_mesh._write_collada(self._meshes, self._path)
        self._root = etree.parse(self._path).getroot()

    def tearDown(self):
        import shutil

        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_ids_are_unique_across_geometries(self):
        """Gazebo looks ids up document-wide, so a ``verts-array`` in every
        geometry makes them all read the first one's vertices."""
        ids = [e.get('id') for e in self._root.iter() if e.get('id')]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_reference_resolves(self):
        ids = {e.get('id') for e in self._root.iter() if e.get('id')}
        refs = [value[1:] for e in self._root.iter()
                for value in e.attrib.values() if value.startswith('#')]
        self.assertTrue(refs)
        self.assertEqual([ref for ref in refs if ref not in ids], [])

    def test_ambient_follows_diffuse(self):
        """A black ambient renders every face turned from the light
        black."""
        shadings = [s for s in self._root.iter(self.NS + 'phong')]
        self.assertEqual(len(shadings), 2)
        for shading in shadings:
            self.assertEqual(
                shading.find(self.NS + 'ambient/' + self.NS + 'color').text,
                shading.find(self.NS + 'diffuse/' + self.NS + 'color').text)

    def test_trimesh_still_reads_the_same_geometry_and_colors(self):
        import trimesh

        scene = trimesh.load(self._path, force='scene')
        loaded = sorted(scene.geometry.values(), key=lambda m: len(m.faces))
        expected = sorted(self._meshes, key=lambda m: len(m.faces))
        self.assertEqual([len(m.faces) for m in loaded],
                         [len(m.faces) for m in expected])
        colors = sorted(tuple(int(c) for c in m.visual.material.main_color[:3])
                        for m in loaded)
        self.assertEqual(colors, [(0, 0, 255), (255, 0, 0)])


class TestWriteGltf(unittest.TestCase):
    """A written GLB has to render in Gazebo (ogre2), not only in trimesh.

    A primitive without a material gets the glTF default, which is fully
    metallic and renders black without an environment map; Gazebo ignores
    ``COLOR_0``; and unnamed materials have had their textures mixed up.
    """

    RED = (255, 0, 0, 255)
    GREEN = (0, 255, 0, 255)
    BLUE = (0, 0, 255, 255)

    def setUp(self):
        import trimesh

        self._tmp = tempfile.mkdtemp()
        red = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        red.visual.face_colors = self.RED
        # One mesh with two colors, as a multi-material DAE loads.
        two = trimesh.creation.icosphere()
        colors = np.tile(np.array(self.GREEN, dtype=np.uint8),
                         (len(two.faces), 1))
        colors[len(two.faces) // 2:] = self.BLUE
        two.visual.face_colors = colors
        # No color at all, as an STL loads.
        plain = trimesh.creation.cylinder(radius=0.05, height=0.1)
        self._meshes = [red, two, plain]
        self._faces = sum(len(m.faces) for m in self._meshes)
        self._path = os.path.join(self._tmp, 'parts.glb')
        urdf_mesh._write_gltf(self._meshes, self._path)
        self._gltf = self._read_gltf_json(self._path)

    def tearDown(self):
        import shutil

        shutil.rmtree(self._tmp, ignore_errors=True)

    @staticmethod
    def _read_gltf_json(path):
        import json
        import struct

        with open(path, 'rb') as f:
            data = f.read()
        length = struct.unpack('<I', data[12:16])[0]
        return json.loads(data[20:20 + length])

    def _primitives(self):
        return [primitive for mesh in self._gltf['meshes']
                for primitive in mesh['primitives']]

    def test_every_primitive_has_a_material(self):
        materials = self._gltf.get('materials', [])
        self.assertTrue(materials)
        for primitive in self._primitives():
            self.assertIn('material', primitive)
            self.assertLess(primitive['material'], len(materials))

    def test_materials_are_not_metallic(self):
        for material in self._gltf['materials']:
            self.assertEqual(
                material['pbrMetallicRoughness']['metallicFactor'], 0.0)

    def test_material_names_are_unique(self):
        names = [m.get('name') for m in self._gltf['materials']]
        self.assertNotIn(None, names)
        self.assertEqual(len(names), len(set(names)))

    def test_colors_are_base_colors(self):
        """Gazebo ignores ``COLOR_0``, so the colors have to be in the
        materials."""
        colors = set()
        for primitive in self._primitives():
            self.assertNotIn('COLOR_0', primitive['attributes'])
            factor = self._gltf['materials'][primitive['material']][
                'pbrMetallicRoughness']['baseColorFactor']
            colors.add(tuple(int(round(c * 255)) for c in factor))
        self.assertEqual(colors, {self.RED, self.GREEN, self.BLUE,
                                  (102, 102, 102, 255)})

    def test_geometry_is_unchanged(self):
        import trimesh

        scene = trimesh.load(self._path, force='scene', process=False)
        self.assertEqual(
            sum(len(m.faces) for m in scene.geometry.values()), self._faces)
        expected = trimesh.util.concatenate(
            [m.copy() for m in self._meshes]).bounds
        np.testing.assert_allclose(scene.bounds, expected)

    def test_texture_is_kept(self):
        from PIL import Image
        import trimesh

        box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        uv = np.random.RandomState(0).uniform(size=(len(box.vertices), 2))
        image = Image.new('RGB', (4, 4), (10, 200, 30))
        box.visual = trimesh.visual.TextureVisuals(
            uv=uv, material=trimesh.visual.material.SimpleMaterial(
                image=image))
        path = os.path.join(self._tmp, 'textured.glb')
        urdf_mesh._write_gltf([box], path)
        gltf = self._read_gltf_json(path)
        self.assertEqual(len(gltf['materials']), 1)
        pbr = gltf['materials'][0]['pbrMetallicRoughness']
        self.assertIn('baseColorTexture', pbr)
        self.assertEqual(pbr['metallicFactor'], 0.0)
        self.assertTrue(gltf['materials'][0].get('name'))

    def _write_textured(self, directory, color):
        from PIL import Image
        import trimesh

        box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        uv = np.random.RandomState(0).uniform(size=(len(box.vertices), 2))
        box.visual = trimesh.visual.TextureVisuals(
            uv=uv, material=trimesh.visual.material.SimpleMaterial(
                image=Image.new('RGB', (4, 4), color)))
        directory = os.path.join(self._tmp, directory)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, 'base_link.glb')
        urdf_mesh._write_gltf([box], path)
        return {m['name'] for m in self._read_gltf_json(path)['materials']}

    def test_material_names_differ_between_files_of_one_name(self):
        """Gazebo Harmonic keys an embedded texture by file stem and
        material name, so ``left/base_link.glb`` and
        ``right/base_link.glb`` must not share material names, or one
        shows the other's texture."""
        left = self._write_textured('left', (255, 0, 0))
        right = self._write_textured('right', (0, 255, 0))
        self.assertTrue(left)
        self.assertTrue(right)
        self.assertFalse(left & right)
        for name in left | right:
            self.assertTrue(name.startswith('base_link_'), name)

    def test_material_names_are_stable(self):
        """The same meshes give the same names, wherever they are
        written."""
        self.assertEqual(self._write_textured('first', (255, 0, 0)),
                         self._write_textured('second', (255, 0, 0)))
        path = os.path.join(self._tmp, 'again', 'parts.glb')
        os.makedirs(os.path.dirname(path))
        urdf_mesh._write_gltf([m.copy() for m in self._meshes], path)
        self.assertEqual(
            [m['name'] for m in self._read_gltf_json(path)['materials']],
            [m['name'] for m in self._gltf['materials']])
