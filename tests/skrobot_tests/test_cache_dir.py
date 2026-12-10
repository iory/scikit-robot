import os
import os.path as osp
import shutil
import tempfile
import unittest
from unittest import mock

import skrobot.data as data


class TestGetCacheDir(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        # expanduser reads HOME on POSIX and USERPROFILE on Windows.
        self.env = mock.patch.dict(
            os.environ, {'HOME': self.tmp, 'USERPROFILE': self.tmp})
        self.env.start()
        for key in ('SKROBOT_CACHE_DIR', 'XDG_CACHE_HOME',
                    'PYTEST_XDIST_WORKER'):
            os.environ.pop(key, None)
        self.legacy = mock.patch.object(
            data, '_legacy_cache_dir', osp.join(self.tmp, '.skrobot'))
        self.legacy.start()
        self.shown = mock.patch.object(data, '_legacy_notice_shown', False)
        self.shown.start()

    def tearDown(self):
        self.shown.stop()
        self.legacy.stop()
        self.env.stop()
        shutil.rmtree(self.tmp)

    def test_default_is_dot_cache(self):
        self.assertEqual(data.get_cache_dir(),
                         osp.join(self.tmp, '.cache', 'skrobot'))

    def test_xdg_cache_home(self):
        os.environ['XDG_CACHE_HOME'] = osp.join(self.tmp, 'xdg')
        self.assertEqual(data.get_cache_dir(),
                         osp.join(self.tmp, 'xdg', 'skrobot'))

    def test_skrobot_cache_dir_wins(self):
        os.environ['XDG_CACHE_HOME'] = osp.join(self.tmp, 'xdg')
        os.environ['SKROBOT_CACHE_DIR'] = osp.join(self.tmp, 'mine')
        self.assertEqual(data.get_cache_dir(), osp.join(self.tmp, 'mine'))

    def test_legacy_dir_is_not_used_but_reported_once(self):
        os.makedirs(osp.join(self.tmp, '.skrobot'))
        with mock.patch('sys.stderr') as stderr:
            first = data.get_cache_dir()
            data.get_cache_dir()
        self.assertEqual(first, osp.join(self.tmp, '.cache', 'skrobot'))
        self.assertEqual(stderr.write.call_count, 1)
        self.assertIn('.skrobot', stderr.write.call_args[0][0])

    def test_no_notice_without_legacy_dir(self):
        with mock.patch('sys.stderr') as stderr:
            data.get_cache_dir()
        stderr.write.assert_not_called()

    def test_hint_for_missing_legacy_path(self):
        old = osp.join(self.tmp, '.skrobot', 'pr2_description', 'pr2.urdf')
        new = osp.join(self.tmp, '.cache', 'skrobot',
                       'pr2_description', 'pr2.urdf')
        hint = data.legacy_cache_hint(old)
        self.assertIn('Try: ' + new, hint)
        self.assertIn('not downloaded yet', hint)
        os.makedirs(osp.dirname(new))
        open(new, 'w').close()
        hint = data.legacy_cache_hint(old)
        self.assertIn('Try: ' + new, hint)
        self.assertNotIn('not downloaded yet', hint)

    def test_no_hint_for_other_or_existing_paths(self):
        self.assertEqual(
            data.legacy_cache_hint(osp.join(self.tmp, 'robot.urdf')), '')
        self.assertEqual(
            data.legacy_cache_hint(osp.join(self.tmp, '.skrobotx', 'a')), '')
        existing = osp.join(self.tmp, '.skrobot', 'a.urdf')
        os.makedirs(osp.dirname(existing))
        open(existing, 'w').close()
        self.assertEqual(data.legacy_cache_hint(existing), '')

    def test_no_hint_when_legacy_dir_is_the_cache(self):
        os.environ['SKROBOT_CACHE_DIR'] = osp.join(self.tmp, '.skrobot')
        self.assertEqual(data.legacy_cache_hint(
            osp.join(self.tmp, '.skrobot', 'missing.urdf')), '')
