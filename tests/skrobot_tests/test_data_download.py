import hashlib
import http.server
import os
import tempfile
import threading
import unittest
from unittest import mock

from skrobot import data


CONTENT = b'robot'


class TestRetrieve(unittest.TestCase):

    def setUp(self):
        self.statuses = []  # answers to give, 200 once they run out
        self.requests = 0
        test = self

        class Handler(http.server.BaseHTTPRequestHandler):

            def do_GET(self):
                test.requests += 1
                status = test.statuses.pop(0) if test.statuses else 200
                self.send_response(status)
                self.send_header('Content-Length', str(len(CONTENT)))
                self.end_headers()
                self.wfile.write(CONTENT)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = 'http://127.0.0.1:{}/model'.format(server.server_port)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for patch in (mock.patch.dict(os.environ,
                                      SKROBOT_CACHE_DIR=tmp.name,
                                      NO_PROXY='127.0.0.1'),
                      mock.patch('time.sleep')):
            patch.start()
            self.addCleanup(patch.stop)

    def retrieve(self):
        fname = os.path.join('sub', 'model')
        data._retrieve(self.url, fname, hashlib.md5(CONTENT).hexdigest())
        return os.path.join(data.get_cache_dir(), fname)

    def test_retries_after_503(self):
        self.statuses = [503, 503]
        path = self.retrieve()
        self.assertEqual(self.requests, 3)
        with open(path, 'rb') as f:
            self.assertEqual(f.read(), CONTENT)

    def test_raises_when_every_attempt_fails(self):
        self.statuses = [503] * 100
        with self.assertRaisesRegex(Exception, '503'):
            self.retrieve()
        self.assertEqual(self.requests, 1 + data._DOWNLOAD_RETRIES)

    def test_does_not_download_a_file_that_is_there(self):
        self.retrieve()
        self.retrieve()
        self.assertEqual(self.requests, 1)


if __name__ == '__main__':
    unittest.main()
