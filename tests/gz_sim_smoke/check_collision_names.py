"""Compare gz_collision_names with what Gazebo's URDF conversion produces.

Usage: ``python3 check_collision_names.py <collision_names dir>``

The directory (written by make_package.py) holds URDFs and expected.json:
per URDF, per Gazebo link, the collision names skrobot predicts.  Each URDF
is converted with ``gz sdf -p`` and its collision names compared.  Needs
only the standard library and a sourced ROS environment (for ``gz``).
"""

import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


def main():
    case_dir = Path(sys.argv[1])
    expected = json.loads((case_dir / "expected.json").read_text(encoding="utf-8"))
    failed = False
    for filename, links in expected.items():
        sdf = subprocess.run(["gz", "sdf", "-p", str(case_dir / filename)],
                             check=True, capture_output=True, text=True).stdout
        actual = {link.get("name"): sorted(c.get("name") for c in link.findall("collision"))
                  for link in ET.fromstring(sdf).iter("link")}
        actual = {k: v for k, v in actual.items() if v}
        if actual == links:
            print("OK   {}: {}".format(filename, actual))
        else:
            failed = True
            print("FAIL {}\n  gz sdf -p: {}\n  skrobot:   {}".format(filename, actual, links))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
