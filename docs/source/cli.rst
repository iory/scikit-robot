Command Line Interface (CLI)
============================

Scikit-robot provides a unified command-line interface through the ``skr`` command, which consolidates all robot-related tools into a single entry point. This design makes it easy to discover and use various robot manipulation tools.

Installation
------------

The CLI tools are automatically installed when you install scikit-robot:

.. code-block:: bash

   pip install scikit-robot

Getting Started
---------------

To see all available commands:

.. code-block:: bash

   skr --help

This will display a list of all available subcommands along with their descriptions.

Available Commands
------------------

visualize-urdf
~~~~~~~~~~~~~~

Visualize URDF robot models in an interactive 3D viewer.

.. code-block:: bash

   # Basic usage
   skr visualize-urdf robot.urdf

   # With specific viewer
   skr visualize-urdf robot.urdf --viewer trimesh
   skr visualize-urdf robot.urdf --viewer pyrender
   skr visualize-urdf robot.urdf --viewer viser

Available Viewers
^^^^^^^^^^^^^^^^^

- **pyrender** (default): OpenGL-based viewer with keyboard shortcuts for joint axis display and collision mesh toggling.
- **trimesh**: Trimesh-based viewer using the trimesh rendering engine.
- **viser**: Web-based viewer that opens in your browser. Provides interactive GUI sliders for manipulating joint angles in real-time. Ideal for remote visualization and environments without display servers.

Viser Viewer
^^^^^^^^^^^^

The viser viewer provides a browser-based 3D visualization with an interactive GUI panel for controlling robot joint angles.

.. image:: ../image/viser-viewer.jpg
   :width: 800px
   :align: center
   :alt: Viser viewer with joint angle sliders

Features:

- **Web-based**: Opens automatically in your default browser
- **Joint Sliders**: Each joint has a slider to control its angle in real-time
- **Grouped Controls**: Joints are organized into collapsible folders by module/link group
- **Remote Access**: Can be accessed from other devices on the network

convert-urdf-mesh
~~~~~~~~~~~~~~~~~

Convert mesh files referenced in URDF to different formats or simplify them.

.. code-block:: bash

   # Convert meshes
   skr convert-urdf-mesh robot.urdf --output converted_robot.urdf

   # Simplify meshes with voxel size
   skr convert-urdf-mesh robot.urdf --voxel-size 0.001

   # Convert to STL format
   skr convert-urdf-mesh robot.urdf --output robot_stl.urdf -f stl

   # Force visual mesh origins to zero (coincide with link origins)
   skr convert-urdf-mesh robot.urdf --output converted.urdf --force-zero-origin

The ``--force-zero-origin`` option forces the visual mesh origin to coincide with the link origin. For more details on URDF structure and visual origins, see :doc:`tutorials/urdf_manipulation`.

change-urdf-root
~~~~~~~~~~~~~~~~

Change the root link of a URDF file to a different link.

.. code-block:: bash

   # Change root link
   skr change-urdf-root robot.urdf new_root_link output.urdf
   
   # List available links
   skr change-urdf-root robot.urdf --list
   
   # Verbose output
   skr change-urdf-root robot.urdf new_root output.urdf --verbose

reparent-urdf
~~~~~~~~~~~~~

Move a link, together with its subtree, under a different parent link. Every
link keeps its world pose at the zero configuration: only the parent and
``<origin>`` of the joint whose child is the moved link change, and that joint
keeps its name, type, axis and limits. Moving a link under itself or one of its
descendants, or moving the root link, is rejected.

.. code-block:: bash

   # Hang camera_link under head_link
   skr reparent-urdf robot.urdf output.urdf --move camera_link:head_link

   # Several moves, applied in order
   skr reparent-urdf robot.urdf output.urdf \
       --move camera_link:head_link --move imu_link:torso_link

   # Also rename the moved joint
   skr reparent-urdf robot.urdf output.urdf \
       --move camera_link:head_link:head_to_camera_joint

modularize-urdf
~~~~~~~~~~~~~~~

Modularize URDF files by breaking them into reusable components.

.. code-block:: bash

   skr modularize-urdf robot.urdf --output modular_robot.xacro

urdf-hash
~~~~~~~~~

Calculate a hash value for URDF files to track changes and versions.

.. code-block:: bash

   skr urdf-hash robot.urdf

visualize-mesh
~~~~~~~~~~~~~~

Visualize individual mesh files in 3D.

.. code-block:: bash

   skr visualize-mesh mesh_file.stl
   skr visualize-mesh mesh_file.obj

convert-wheel-collision
~~~~~~~~~~~~~~~~~~~~~~~

Convert wheel collision models in URDF files.

.. code-block:: bash

   skr convert-wheel-collision robot.urdf --output converted.urdf

generate-robot-class
~~~~~~~~~~~~~~~~~~~~

Generate Python robot class from URDF geometry. This tool automatically detects
kinematic chains (arms, legs, head, torso) and generates a Python class with
appropriate properties and end-effector coordinates.

No LLM or API keys required - uses only URDF structure and geometry.

.. code-block:: bash

   # Generate robot class and print to stdout
   skr generate-robot-class robot.urdf

   # Save to file
   skr generate-robot-class robot.urdf --output MyRobot.py

   # Specify custom class name
   skr generate-robot-class robot.urdf --class-name MyCustomRobot --output MyRobot.py

   # Show detected groups without generating code
   skr generate-robot-class robot.urdf --show-groups

Backward Compatibility
----------------------

For backward compatibility, the original individual commands are still available
for the following subcommands (the others are only reachable through ``skr``):

.. code-block:: bash

   # These commands work the same as their skr equivalents
   visualize-urdf robot.urdf
   convert-urdf-mesh robot.urdf --output converted.urdf
   change-urdf-root robot.urdf new_root output.urdf
   reparent-urdf robot.urdf output.urdf --move camera_link:head_link
   modularize-urdf robot.urdf --output modular.xacro
   urdf-hash robot.urdf
   visualize-mesh mesh_file.stl
   convert-wheel-collision robot.urdf --output converted.urdf
   urdf-tree robot.urdf
   convert-urdf-to-mjcf robot.urdf
   convert-urdf-to-usd robot.urdf
   convert-urdf-for-gazebo robot.urdf
   canonicalize-urdf robot.urdf

Getting Help
------------

Each subcommand provides its own help information:

.. code-block:: bash

   # General help
   skr --help
   
   # Help for specific commands
   skr visualize-urdf --help
   skr convert-urdf-mesh --help
   skr change-urdf-root --help

Examples
--------

Here are some common usage examples:

Visualizing a Robot Model
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Download a sample robot model and visualize it
   skr visualize-urdf ~/.cache/skrobot/pr2_description/pr2.urdf --viewer trimesh

Converting Mesh Formats
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Convert all meshes in a URDF to STL format
   skr convert-urdf-mesh robot.urdf --output robot_stl.urdf -f stl
   
   # Simplify meshes by decimation
   skr convert-urdf-mesh robot.urdf -d 0.98 --output simplified.urdf

Changing Robot Structure
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # First, see what links are available
   skr change-urdf-root robot.urdf --list
   
   # Then change the root to a specific link
   skr change-urdf-root robot.urdf base_link new_robot.urdf

Architecture
------------

The CLI system is designed to be extensible. New commands can be added by:

1. Creating a new Python module in ``skrobot/apps/`` with a ``main()`` function
2. The CLI will automatically discover and register the new command
3. Command names are derived from the module filename (underscores become hyphens)

This modular design makes it easy to add new functionality while maintaining a consistent interface.