import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


def _repo_root():
    return Path(__file__).resolve().parents[3]


def _python_with_x_server_command(script):
    python_cmd = [sys.executable, '-c', script]
    if os.environ.get('DISPLAY'):
        return python_cmd
    xvfb_run = shutil.which('xvfb-run')
    if xvfb_run:
        return [xvfb_run, '-a'] + python_cmd
    return None


class TestTrimeshSceneViewerSaveImage(unittest.TestCase):
    """``TrimeshSceneViewer.save_image`` writes the rendered scene.

    Each case runs in a subprocess so that a crash inside OpenGL (the
    segmentation fault reported in issue #241) fails the test instead of
    killing the pytest worker, and so the viewer's singleton and pyglet
    event loop do not leak into other tests.
    """

    def _run_capture_script(self, script, timeout=180):
        if sys.platform == 'darwin':
            # On macOS the viewer renders on the main thread and needs a
            # real window server; CI covers this on Linux under xvfb.
            self.skipTest('runs under an X server (Linux CI)')
        cmd = _python_with_x_server_command(script)
        if cmd is None:
            self.skipTest('requires an X server or xvfb-run')
        env = os.environ.copy()
        existing = env.get('PYTHONPATH')
        env['PYTHONPATH'] = str(_repo_root()) + (
            os.pathsep + existing if existing else '')
        return subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            timeout=timeout,
        )

    def test_save_image_captures_scene_pixels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'trimesh.png')
            script = textwrap.dedent(
                """
                import json
                import os
                import sys

                import numpy as np
                from PIL import Image

                sys.path.insert(0, {repo_root!r})
                import skrobot
                from skrobot.viewers import TrimeshSceneViewer

                viewer = TrimeshSceneViewer(resolution=(320, 240))
                viewer.add(skrobot.models.PR2())
                viewer.show()
                viewer.set_camera(angles=[0.0, 0.0, np.pi / 2.0])
                with open({path!r}, 'wb') as file_obj:
                    viewer.save_image(file_obj)

                image = np.array(Image.open({path!r}).convert('RGB'))
                background = image[0, 0, :].astype(np.int16)
                diff = np.abs(image.astype(np.int16) - background)
                fraction = float(np.any(diff > 0, axis=2).mean())
                stats = {{
                    'size': int(os.path.getsize({path!r})),
                    'shape': list(image.shape),
                    'fraction': fraction,
                }}
                print('TRIMESH_SAVE_IMAGE_STATS=' + json.dumps(stats))
                sys.stdout.flush()
                # The viewer has no close(); its pyglet loop runs in a daemon
                # thread. Leave without interpreter teardown racing it.
                os._exit(0)
                """.format(repo_root=str(_repo_root()), path=path))
            proc = self._run_capture_script(script)
            msg = 'returncode: {}\nstdout:\n{}\nstderr:\n{}'.format(
                proc.returncode, proc.stdout, proc.stderr)
            self.assertEqual(proc.returncode, 0, msg=msg)
            lines = [
                line for line in proc.stdout.splitlines()
                if line.startswith('TRIMESH_SAVE_IMAGE_STATS=')
            ]
            self.assertTrue(lines, msg=msg)
            stats = json.loads(lines[-1].split('=', 1)[1])
            self.assertGreater(stats['size'], 0, msg=msg)
            self.assertEqual(stats['shape'][:2], [240, 320], msg=msg)
            self.assertGreater(stats['fraction'], 0.02, msg=msg)

    def test_save_image_raises_before_show(self):
        script = textwrap.dedent(
            """
            import json
            import os
            import sys

            sys.path.insert(0, {repo_root!r})
            from skrobot.viewers import TrimeshSceneViewer

            viewer = TrimeshSceneViewer(resolution=(160, 120))
            try:
                viewer.save_image(os.devnull)
            except RuntimeError as exc:
                payload = {{'raised': True, 'message': str(exc)}}
            else:
                payload = {{'raised': False, 'message': ''}}
            print('TRIMESH_SAVE_IMAGE_ERROR=' + json.dumps(payload))
            sys.stdout.flush()
            os._exit(0)
            """.format(repo_root=str(_repo_root())))
        proc = self._run_capture_script(script)
        msg = 'returncode: {}\nstdout:\n{}\nstderr:\n{}'.format(
            proc.returncode, proc.stdout, proc.stderr)
        self.assertEqual(proc.returncode, 0, msg=msg)
        lines = [
            line for line in proc.stdout.splitlines()
            if line.startswith('TRIMESH_SAVE_IMAGE_ERROR=')
        ]
        self.assertTrue(lines, msg=msg)
        payload = json.loads(lines[-1].split('=', 1)[1])
        self.assertTrue(payload['raised'], msg=msg)
        self.assertIn('show()', payload['message'], msg=msg)
