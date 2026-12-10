#!/usr/bin/env python3

import argparse
import os
import sys

from skrobot.data import legacy_cache_hint
from skrobot.urdf import reparent_link_file


def _parse_move(text):
    """Parse ``LINK:NEW_PARENT`` or ``LINK:NEW_PARENT:JOINT_NAME``.

    Parameters
    ----------
    text : str
        Value given to ``--move``.

    Returns
    -------
    move : tuple of str
        ``(link, new_parent)`` or ``(link, new_parent, joint_name)``.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value does not have two or three non-empty fields.
    """
    fields = text.split(':')
    if len(fields) not in (2, 3) or not all(fields):
        raise argparse.ArgumentTypeError(
            "expected LINK:NEW_PARENT or LINK:NEW_PARENT:JOINT_NAME, "
            "got '{}'".format(text))
    return tuple(fields)


def main():
    """Main entry point for the reparent_urdf command.

    Moves links (each with its subtree) under different parent links while
    keeping every link's world pose at the zero configuration, and writes the
    result to a new URDF file.

    """
    parser = argparse.ArgumentParser(
        description='Move links (with their subtrees) under different '
                    'parent links, keeping every link\'s world pose at the '
                    'zero configuration',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Hang 'camera_link' under 'head_link' instead of its current parent
  reparent_urdf robot.urdf output.urdf --move camera_link:head_link

  # Several moves, applied in order
  reparent_urdf robot.urdf output.urdf \\
      --move camera_link:head_link --move imu_link:torso_link

  # Also rename the moved joint
  reparent_urdf robot.urdf output.urdf \\
      --move camera_link:head_link:head_to_camera_joint
        """)

    parser.add_argument(
        'input_urdf',
        type=str,
        help='Path to the input URDF file')

    parser.add_argument(
        'output_urdf',
        type=str,
        help='Path to the output URDF file')

    parser.add_argument(
        '--move', '-m',
        type=_parse_move,
        action='append',
        required=True,
        metavar='LINK:NEW_PARENT[:JOINT_NAME]',
        help='Move LINK under NEW_PARENT. The joint whose child is LINK is '
             'kept (type, axis, limits) and only its parent and origin '
             'change; give JOINT_NAME to also rename it. May be repeated; '
             'moves are applied in order.')

    parser.add_argument(
        '--force', '-f',
        action='store_true',
        help='Overwrite output file if it exists')

    args = parser.parse_args()

    if not os.path.exists(args.input_urdf):
        print("Error: Input URDF file '{}' not found{}".format(
            args.input_urdf, legacy_cache_hint(args.input_urdf)),
            file=sys.stderr)
        sys.exit(1)

    output_urdf = os.path.abspath(args.output_urdf)
    if os.path.exists(output_urdf) and not args.force:
        print("Error: Output file '{}' already exists. "
              "Use --force to overwrite.".format(output_urdf),
              file=sys.stderr)
        sys.exit(1)

    try:
        joint_names = reparent_link_file(
            args.input_urdf, args.move, output_urdf)
    except ValueError as e:
        print("Error: {}".format(e), file=sys.stderr)
        sys.exit(1)

    for move, joint_name in zip(args.move, joint_names):
        print("Moved link '{}' under '{}' (joint '{}')".format(
            move[0], move[1], joint_name))
    print("Modified URDF saved to: {}".format(output_urdf))


if __name__ == '__main__':
    main()
