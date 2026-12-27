#!/usr/bin/env python
"""Download the robot-model archives the tests use into one directory.

    python .github/scripts/fetch_test_models.py <directory>

``tests/conftest.py`` copies them from there into the cache of every
pytest-xdist worker. An archive that is already there with the right hash is
not downloaded again.

The URLs and hashes are not repeated here: this calls the functions of
``skrobot.data`` with the extraction left out. The module is loaded by path,
so only its own dependencies (pooch and filelock) have to be installed.
"""

import importlib.util
import os
import pathlib
import sys
import time


# Waits between rounds, on top of the retries skrobot.data makes for a single
# file: GitHub has kept answering 503 for longer than those last.
ROUND_WAITS = (30, 60, 120)


def load_data_module():
    path = (pathlib.Path(__file__).resolve().parents[2]
            / 'skrobot' / 'data' / '__init__.py')
    spec = importlib.util.spec_from_file_location('skrobot_data', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch_all(data):
    data.bunny_objpath()
    data.aero_urdfpath()
    data.differential_wrist_sample_urdfpath()
    data.fetch_urdfpath()
    data.g1_urdfpath()
    data.griphis_urdfpath()
    data.hydrus_urdfpath()
    data.jaxon_urdfpath()
    data.jedy_urdfpath()
    data.jedy_urdfpath(light=True)
    data.nextage_urdfpath()
    data.panda_urdfpath()
    data.pr2_urdfpath()
    data.rover_armed_tycoon_urdfpath()


def main():
    os.environ['SKROBOT_CACHE_DIR'] = os.path.abspath(sys.argv[1])
    data = load_data_module()
    retrieve = data._retrieve

    def download_only(url, fname, md5, extract=False):
        retrieve(url, fname, md5, extract=False)

    data._retrieve = download_only
    for wait in ROUND_WAITS:
        try:
            fetch_all(data)
            return
        except Exception as e:
            print('::warning::{}: {}; trying again in {} s'.format(
                type(e).__name__, e, wait), flush=True)
            time.sleep(wait)
    fetch_all(data)


if __name__ == '__main__':
    main()
