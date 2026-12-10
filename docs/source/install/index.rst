.. _install:

Installation and Setup Guide
============================

Quick Install with uv (Recommended)
-----------------------------------

`uv <https://docs.astral.sh/uv/>`_ is a fast Python package manager that makes
installation simple and fast.

If you don't have uv installed, you can install it with:

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh

Create a virtual environment and install scikit-robot:

.. code-block:: bash

   uv venv
   source .venv/bin/activate  # Linux/macOS
   # .venv\Scripts\activate   # Windows
   uv pip install scikit-robot

To install with all optional dependencies (Pybullet, open3d, JAX, etc.):

.. code-block:: bash

   uv pip install "scikit-robot[all]"

Python Installation with pip
----------------------------
This package is pip-installable for any Python version. Simply run the
following command:

.. code-block:: bash

   pip install scikit-robot

To install with all optional dependencies:

.. code-block:: bash

   pip install "scikit-robot[all]"

Data Cache Directory
--------------------

Robot models and other data (simplified meshes, signed distance fields,
convex decompositions) are downloaded or computed on first use and cached in

- ``$SKROBOT_CACHE_DIR``, if set; otherwise
- ``$XDG_CACHE_HOME/skrobot``, if ``XDG_CACHE_HOME`` is set; otherwise
- ``~/.cache/skrobot`` (on Linux, macOS and Windows alike).

``skrobot.data.get_cache_dir()`` returns the directory in use.

.. note::

   Versions up to 0.4.30 used ``~/.skrobot``. That directory is no longer
   read: the data is downloaded again into the new location, and a notice is
   printed while ``~/.skrobot`` still exists. Delete it to free the space, or
   keep using it with:

   .. code-block:: bash

      export SKROBOT_CACHE_DIR=~/.skrobot

Installing in Development Mode
------------------------------
If you're planning on contributing to this repository,
please see the :ref:`development`.
