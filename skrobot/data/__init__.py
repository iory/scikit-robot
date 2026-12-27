import os
import os.path as osp
import sys


data_dir = osp.abspath(osp.dirname(__file__))

# Cache location used up to scikit-robot 0.4.30. Only consulted to tell
# users that it is no longer read.
_legacy_cache_dir = osp.expanduser('~/.skrobot')
_legacy_notice_shown = False

_pooch = None

# Attempts after the first one that failed. pooch waits 1, 2, 3, ... seconds
# between them, so a download that cannot succeed is given up on after 10 s.
_DOWNLOAD_RETRIES = 4


def _lazy_pooch():
    global _pooch
    if _pooch is None:
        import pooch
        _pooch = pooch
    return _pooch


def _default_cache_dir():
    """Return ``$XDG_CACHE_HOME/skrobot``, or ``~/.cache/skrobot``.

    The XDG location is used on every platform, macOS included, so that a
    path such as ``~/.cache/skrobot/pr2_description/pr2.urdf`` written in the
    documentation is the same everywhere.
    """
    xdg_cache_home = os.environ.get('XDG_CACHE_HOME')
    if not xdg_cache_home:
        xdg_cache_home = osp.expanduser(osp.join('~', '.cache'))
    return osp.join(xdg_cache_home, 'skrobot')


def _notify_legacy_cache_dir(cache_dir):
    """Tell the user once that ``~/.skrobot`` is no longer used.

    Files there are not moved or read: robot descriptions are downloaded
    again into the new location.
    """
    global _legacy_notice_shown
    if _legacy_notice_shown:
        return
    _legacy_notice_shown = True
    if not osp.isdir(_legacy_cache_dir):
        return
    sys.stderr.write(
        '[skrobot] The default cache directory is now {new} '
        '(it was {old} up to scikit-robot 0.4.30).\n'
        '          Data is downloaded again into the new directory; '
        '{old} is no longer read.\n'
        '          Delete {old} to free the space and silence this notice, or\n'
        '          set SKROBOT_CACHE_DIR={old} to keep using it.\n'
        .format(new=cache_dir, old=_legacy_cache_dir)
    )


def legacy_cache_hint(path):
    """Explain a missing path that points into the old ``~/.skrobot`` cache.

    Command-line tools append this to their "file not found" error, so a
    command copied from documentation written before scikit-robot 0.5.0
    (e.g. ``skr visualize-urdf ~/.skrobot/pr2_description/pr2.urdf``) says
    where the file lives now.

    Parameters
    ----------
    path : str or os.PathLike
        The path the user gave.

    Returns
    -------
    str
        A hint starting with a newline when ``path`` is under ``~/.skrobot``,
        does not exist, and ``~/.skrobot`` is not the cache directory in use;
        otherwise an empty string.
    """
    abs_path = osp.abspath(osp.expanduser(os.fspath(path)))
    legacy = osp.abspath(_legacy_cache_dir)
    if osp.exists(abs_path):
        return ''
    if abs_path != legacy and not abs_path.startswith(legacy + os.sep):
        return ''
    cache_root = os.environ.get('SKROBOT_CACHE_DIR') or _default_cache_dir()
    if osp.abspath(osp.expanduser(cache_root)) == legacy:
        return ''
    new_path = osp.join(cache_root, osp.relpath(abs_path, legacy))
    hint = ('\nHint: since scikit-robot 0.5.0 downloaded data is cached in {root}, '
            'not {legacy}.\n      Try: {new}'
            .format(root=cache_root, legacy=legacy, new=new_path))
    if not osp.exists(new_path):
        hint += ('\n      (not downloaded yet: it is fetched on first use, '
                 'e.g. by loading the robot with skrobot.models)')
    return hint


def get_cache_dir():
    """Return the directory where scikit-robot caches downloaded data.

    Returns
    -------
    str
        ``SKROBOT_CACHE_DIR`` if set, otherwise ``$XDG_CACHE_HOME/skrobot``
        (``~/.cache/skrobot`` when ``XDG_CACHE_HOME`` is unset). Under
        pytest-xdist a per-worker subdirectory is appended.
    """
    cache_dir = os.environ.get('SKROBOT_CACHE_DIR')
    if not cache_dir:
        cache_dir = _default_cache_dir()
        _notify_legacy_cache_dir(cache_dir)
    worker = os.environ.get('PYTEST_XDIST_WORKER')
    if worker:
        cache_dir = osp.join(cache_dir, worker)
    return cache_dir


def _print_download_error(url, fname, cache_dir, exc):
    """Write a clearly-formatted, coloured download failure notice to stderr."""
    use_color = sys.stderr.isatty()
    red = '\033[31m' if use_color else ''
    bold = '\033[1m' if use_color else ''
    reset = '\033[0m' if use_color else ''
    target = osp.join(cache_dir, fname)
    sys.stderr.write(
        '\n{red}{bold}[skrobot] Failed to download robot-description data.{reset}\n'
        '  {bold}File:{reset}   {fname}\n'
        '  {bold}URL:{reset}    {url}\n'
        '  {bold}Target:{reset} {target}\n'
        '  {bold}Reason:{reset} {cls}: {msg}\n'
        '  {bold}Hint:{reset}   check network connection, DNS, proxy or firewall,\n'
        '          then retry. Cached files under {cache_dir} are reused if intact.\n\n'
        .format(
            red=red, bold=bold, reset=reset,
            fname=fname, url=url, target=target, cache_dir=cache_dir,
            cls=type(exc).__name__, msg=str(exc) or '(no detail)',
        )
    )


def _retrieve(url, fname, md5, extract=False):
    """Download (and optionally extract) a file under the cache dir.

    Parameters
    ----------
    url : str
        Download URL.
    fname : str
        File name relative to the cache directory. May contain subdirectories,
        e.g. ``"mesh/bunny.obj"``.
    md5 : str
        Expected MD5 hash of the downloaded file.
    extract : bool
        If True, the downloaded file is treated as a tar archive and extracted
        into the cache directory (the archive's parent directory).

    Notes
    -----
    A per-archive file lock is used so that concurrent processes (e.g. pytest
    workers running via pytest-xdist) cannot race on the same archive. Without
    the lock, one worker can observe a half-extracted tarball written by
    another worker and raise ``ValueError: ... is not a file``.

    A failed download is retried ``_DOWNLOAD_RETRIES`` times, because GitHub
    now and then answers 503 for a file it serves a moment later.
    ``pooch.retrieve`` has no such option, hence the ``Pooch`` object.

    On download failure the original exception is re-raised unchanged; a
    human-readable summary is additionally written to stderr so that users
    running scripts interactively are not left reading a bare stack trace.
    """
    from filelock import FileLock

    pooch = _lazy_pooch()
    cache_dir = get_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)

    lock_path = osp.join(cache_dir, '.{}.lock'.format(fname.replace(os.sep, '_')))
    processor = pooch.Untar(extract_dir='.') if extract else None
    try:
        with FileLock(lock_path):
            pooch.create(
                path=cache_dir,
                base_url='',
                registry={fname: 'md5:{}'.format(md5)},
                urls={fname: url},
                retry_if_failed=_DOWNLOAD_RETRIES,
            ).fetch(fname, processor=processor)
    except Exception as e:
        _print_download_error(url, fname, cache_dir, e)
        raise


def bunny_objpath():
    path = osp.join(get_cache_dir(), 'mesh', 'bunny.obj')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://raw.githubusercontent.com/iory/scikit-robot-models/main/data/bunny.obj',  # NOQA
        fname=osp.join('mesh', 'bunny.obj'),
        md5='19bd31bde1fcf5242a8a82ed4ac03c72',
    )
    return path


def aero_urdfpath(use_hand=True):
    """Return the path to the SEED-Noid / Aero URDF.

    Parameters
    ----------
    use_hand : bool
        If True, return the model with the SEED hand (``aero.urdf``).
        If False, return the hand-less model whose arms end at the
        ``*_eef_*`` frames (``aero_nohand.urdf``).
    """
    name = 'aero.urdf' if use_hand else 'aero_nohand.urdf'
    path = osp.join(get_cache_dir(), 'aero_description',
                    'typeJSK', 'urdf', name)
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/aero_description.tar.gz',  # NOQA
        fname='aero_description.tar.gz',
        md5='9e1e0b22c01652677150cbfc45541eb9',
        extract=True,
    )
    return path


def fetch_urdfpath():
    # v2 turns head_camera_rgb_optical_frame to face forward. It lives in its
    # own cache directory so that a cached v1 is not picked up.
    path = osp.join(get_cache_dir(), 'fetch_description_v2',
                    'fetch_description', 'fetch.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/fetch_description_v2.tar.gz',  # NOQA
        fname=osp.join('fetch_description_v2', 'fetch_description.tar.gz'),
        md5='c56bc7a94cc70e772d03c13dc2b41625',
        extract=True,
    )
    return path


def griphis_urdfpath():
    path = osp.join(get_cache_dir(),
                    'griphis_description', 'urdf', 'griphis.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/griphis_description.tar.gz',  # NOQA
        fname='griphis_description.tar.gz',
        md5='e74a5e9887b51a918227b4fc185a6a33',
        extract=True,
    )
    return path


def hydrus_urdfpath():
    path = osp.join(get_cache_dir(),
                    'hydrus_description', 'urdf', 'hydrus.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/hydrus_description.tar.gz',  # NOQA
        fname='hydrus_description.tar.gz',
        md5='88bf5714a51dcbde5b6fa37802973eeb',
        extract=True,
    )
    return path


def jaxon_urdfpath():
    """Path to the JAXON JVRC humanoid URDF.

    Downloads a pinned snapshot of upstream
    `robot-descriptions/jaxon_description
    <https://github.com/robot-descriptions/jaxon_description>`_,
    licensed under CC BY-SA 4.0.
    """
    sha = '4a0cb7a4a737864312f8d6e3f89823a741539bfc'
    base = 'jaxon_description-{}'.format(sha)
    path = osp.join(get_cache_dir(), base, 'urdf', 'jaxon_jvrc.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url=('https://github.com/robot-descriptions/jaxon_description'
             '/archive/{}.tar.gz'.format(sha)),
        fname='{}.tar.gz'.format(base),
        md5='9252ff96753e2c788dd6681bdf0597be',
        extract=True,
    )
    return path


def g1_urdfpath(dof=23):
    """Path to the Unitree G1 humanoid URDF.

    Downloads a pinned snapshot of
    `isri-aist/g1_description
    <https://github.com/isri-aist/g1_description>`_ (URDF + STL meshes
    derived from Unitree's official ``g1_description``), licensed under
    BSD-3-Clause. The same archive also ships reference MJCF files under
    ``mjcf/`` which are handy for cross-checking our URDF->MJCF converter.

    Parameters
    ----------
    dof : int
        Which G1 variant to load. ``23`` (default: 12 leg + waist_yaw + 10 arm
        joints, the standard locomotion model) or ``29`` (adds waist
        roll/pitch and wrist pitch/yaw).
    """
    if dof not in (23, 29):
        raise ValueError('g1 dof must be 23 or 29, got {}'.format(dof))
    sha = 'e4fa30ffcd239fe405ec3942a58b554131598615'
    base = 'g1_description-{}'.format(sha)
    path = osp.join(get_cache_dir(), base, 'urdf', 'g1_{}dof.urdf'.format(dof))
    if osp.exists(path):
        return path
    _retrieve(
        url=('https://github.com/isri-aist/g1_description'
             '/archive/{}.tar.gz'.format(sha)),
        fname='{}.tar.gz'.format(base),
        md5='849dc7df75eab91509e345c554e926b2',
        extract=True,
    )
    return path


def jedy_urdfpath(light=False, draco=False):
    """Return the path to the Jedy URDF.

    Parameters
    ----------
    light : bool
        If True, return the light model: circuit boards and parts under
        1 cm are dropped and the other meshes simplified within 0.5 mm
        (about 110,000 faces instead of 700,000), for simulators and
        browsers. Joints, links and collision geometry are the same.
    draco : bool
        If True, return the Draco model, rebuilt from the CAD: circuit
        boards removed, meshes simplified within 0.5 mm per part (about
        370,000 faces) and Draco-compressed (0.8 MB download), inertial
        parameters summed from the CAD parts, per-part convex collision
        hulls, and the camera, laser, wheel and base_footprint frames
        taken from the CAD. Arm and head joints are the same as the full
        model's relative to ``base_link``; ``base_footprint`` lies on the
        floor, 10.75 mm above ``base_link``, where the full model has the
        two coincide. Loading it needs DracoPy (``pip install DracoPy``);
        Gazebo and RViz cannot read its meshes.

    Raises
    ------
    ValueError
        If both ``light`` and ``draco`` are True.
    ImportError
        If ``draco`` is True and DracoPy is not installed.
    """
    if light and draco:
        raise ValueError('light and draco are separate models; '
                         'choose one')
    if draco:
        from skrobot.utils.draco import is_dracopy_available
        if not is_dracopy_available():
            raise ImportError(
                'The Draco Jedy model needs DracoPy to decode its meshes. '
                'Install it with: pip install DracoPy')
        name, md5 = ('jedy_draco_description',
                     'eaaa5dc19a12ab01e3144a1964184ce9')
    elif light:
        name, md5 = ('jedy_light_description',
                     'c11a5d5e30b69c8c248935ee489fd8e0')
    else:
        name, md5 = 'jedy_description', '620dd412c96ed492e4c2f224c36ab798'
    path = osp.join(get_cache_dir(), name, 'urdf', 'jedy.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/{}.tar.gz'.format(name),  # NOQA
        fname='{}.tar.gz'.format(name),
        md5=md5,
        extract=True,
    )
    return path


def kuka_urdfpath():
    return osp.join(data_dir, 'kuka_description', 'kuka.urdf')


def nextage_urdfpath():
    path = osp.join(get_cache_dir(), 'nextage_description', 'urdf', 'NextageOpen.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/refs/heads/main/nextage_description.tar.gz',  # NOQA
        fname='nextage_description.tar.gz',
        md5='9805ac9cd97b67056dde31aa88762ec7',
        extract=True,
    )
    return path


def panda_urdfpath():
    path = osp.join(get_cache_dir(), 'franka_description', 'panda.urdf')
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/franka_description.tar.gz',  # NOQA
        fname='franka_description.tar.gz',
        md5='3de5bd15262b519e3beb88f1422032ac',
        extract=True,
    )
    return path


def pr2_urdfpath():
    path = osp.join(get_cache_dir(), 'pr2_description', 'pr2.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/pr2_description.tar.gz',  # NOQA
        fname='pr2_description.tar.gz',
        md5='6e6e2d4f38e2c5c0a93f44b67962b98a',
        extract=True,
    )
    return path


def r8_6_urdfpath():
    return osp.join(data_dir, 'robot_descriptions', 'urdf', 'r8_6.urdf')


#: URDF file names in ``room13bc_description/urdf`` by ``model``.
ROOM13BC_URDFS = {
    'scene': 'room13bc_scene',
    'room': 'room13bc',
    'desk': 'desk',
}


#: ``light`` -> (bundle name, md5 of its .tar.gz).
ROOM13BC_BUNDLES = {
    False: ('room13bc_description', 'ddf85094076e17b3ebfd7245e04425ad'),
    True: ('room13bc_light_description', 'b725f0d85b5e20771040e942b9740a01'),
}


def room13bc_urdfpath(model='scene', glb=False, light=False):
    """Return the path to a URDF of room 13BC, the Jedy exercise room.

    Room 13BC is on the 1st floor of Engineering Building No. 2, the
    University of Tokyo, known as "Mechasta" (メカスタ).

    Parameters
    ----------
    model : str
        ``'scene'``: the room and its 48 folding desks, each desk top on a
        revolute hinge (0 flat, -1.5708 folded up). ``'room'``: floor,
        walls, ceiling, glass partition and whiteboard wall only, all
        fixed. ``'desk'``: a single desk.
    glb : bool
        If True, the URDF whose visuals are GLB meshes (textures embedded,
        Y up as glTF defines). Otherwise OBJ + MTL + PNG.
    light : bool
        If True, the light bundle (``room13bc_light_description``, 1.1 MB
        instead of 54 MB): the same URDFs and OBJ meshes, with textures of
        at most 1024 px stored as JPEG and no GLB. For simulators and
        browsers. Cannot be combined with ``glb``.

    Returns
    -------
    str
        Path to the URDF. Z is up, the floor is at z = 0, units are
        metres; X runs along the room (26.83 m) and Y across it (9.56 m).

    Raises
    ------
    ValueError
        If ``model`` is not one of ``'scene'``, ``'room'``, ``'desk'``, or
        both ``glb`` and ``light`` are set.
    """
    if model not in ROOM13BC_URDFS:
        raise ValueError('model must be one of {}, not {!r}'.format(
            sorted(ROOM13BC_URDFS), model))
    if glb and light:
        raise ValueError('the light bundle has no GLB meshes; pass glb or '
                         'light, not both')
    name = ROOM13BC_URDFS[model] + ('_glb' if glb else '')
    bundle, md5 = ROOM13BC_BUNDLES[light]
    path = osp.join(get_cache_dir(), bundle, 'urdf', '{}.urdf'.format(name))
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/{}.tar.gz'.format(bundle),  # NOQA
        fname='{}.tar.gz'.format(bundle),
        md5=md5,
        extract=True,
    )
    return path


def rover_armed_tycoon_urdfpath():
    path = osp.join(get_cache_dir(),
                    'tycoon_description', 'urdf', 'tycoon_arm_assem.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/tycoon_description.tar.gz',  # NOQA
        fname='tycoon_description.tar.gz',
        md5='166ab45ed6e9b24bfb8d0f7a7eb19186',
        extract=True,
    )
    return path


def differential_wrist_sample_urdfpath():
    path = osp.join(get_cache_dir(),
                    'differential_wrist_sample', 'urdf',
                    'differential_wrist.urdf')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/differential_wrist_sample.tar.gz',  # NOQA
        fname='differential_wrist_sample.tar.gz',
        md5='d8b3c1b4fef700d6e772265fe68867b5',
        extract=True,
    )
    return path


def differential_wrist_sample_joint_limit_table_path():
    path = osp.join(get_cache_dir(),
                    'differential_wrist_sample', 'config',
                    'joint_limit_table.yaml')
    if osp.exists(path):
        return path
    _retrieve(
        url='https://github.com/iory/scikit-robot-models/raw/main/differential_wrist_sample.tar.gz',  # NOQA
        fname='differential_wrist_sample.tar.gz',
        md5='d8b3c1b4fef700d6e772265fe68867b5',
        extract=True,
    )
    return path
