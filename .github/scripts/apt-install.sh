#!/bin/bash
# apt-get update + install that moves on to the next Ubuntu mirror when one
# fails or stops answering, for the GitHub-hosted Ubuntu runners in test.yml.
#
#   .github/scripts/apt-install.sh [apt-get install option]... <package>...
#
# A runner on us-east-1.ec2.archive.ubuntu.com once got no answer for 49 of
# 671 packages, and a bare `apt-get install` sat on them for 30 minutes until
# the job was cancelled; archive.ubuntu.com and security.ubuntu.com did not
# answer either, while azure.archive.ubuntu.com did.  The runner image already
# sends its Ubuntu sources through apt's mirror+file failover
# (/etc/apt/apt-mirrors.txt: its own mirror, then archive, then security),
# and neither that nor apt's timeouts ended the stall, there or in a local
# test, so
# each attempt here runs under `timeout`, and the next attempt points the
# Ubuntu sources (the security pocket included: every archive mirror carries
# it) at the next mirror.  An Ubuntu index that could not be fetched only
# warns in `apt-get update`, and then fails the install as "Unable to locate
# package", which moves on to the next mirror all the same; failing `update`
# itself would also fail on any third-party repository the runner image
# carries.  The mirrors tried are the runner's own (from its mirror list, or
# its plain archive URL), then Azure's, then Canonical's.  Other
# repositories (packages.ros.org, ...) are left as they are, and with no
# Ubuntu source to rewrite (ports.ubuntu.com on arm) there is a single
# attempt against the sources as configured.
#
# A mirror can also be slow without ever stalling: azure.archive.ubuntu.com has
# taken more than 15 minutes over the 515 MB of the Gazebo job, whose own limit
# then ended the job before a second mirror was tried.  Neither
# Acquire::Retries nor Acquire::http::Timeout notices that
# (https://github.com/actions/runner-images/issues/14823), so the packages are
# downloaded in a step of their own with a short limit.  apt keeps the ones
# that are complete, so the next mirror only serves the rest.  A job that uses
# this script needs a timeout-minutes with room for that limit on every mirror.
#
# Environment:
#   APT_MIRRORS           mirrors to try, space separated (default: the
#                         runner's own, then Azure's, then Canonical's)
#   APT_UPDATE_TIMEOUT    seconds per `apt-get update` (default 120)
#   APT_DOWNLOAD_TIMEOUT  seconds per mirror to download the packages
#                         (default 240)
#   APT_INSTALL_TIMEOUT   seconds to install them once downloaded (default 600)
set -u

if [ "$(id -u)" -eq 0 ]; then sudo=(); else sudo=(sudo); fi
update_timeout=${APT_UPDATE_TIMEOUT:-120}
download_timeout=${APT_DOWNLOAD_TIMEOUT:-240}
install_timeout=${APT_INSTALL_TIMEOUT:-600}
apt_opts=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30)
ubuntu_re='mirror\+file:[^ ]+|https?://[^ ]*(archive|security)\.ubuntu\.com/ubuntu/?'

# Some ubuntu-26.04 runners (image 20261207.23.1 on AWS) boot with an empty
# /etc/apt/sources.list.d/ubuntu.sources, so `apt-get update` reads only
# packages.microsoft.com and every install fails as "Unable to locate
# package" without contacting an Ubuntu mirror at all:
# https://github.com/actions/runner-images/issues/15501
# Writing the deb822 source again is the workaround given there. It is
# written only when the file is present but empty, and only on amd64, where
# the Ubuntu archive (rather than ports.ubuntu.com) serves the packages.
deb822=/etc/apt/sources.list.d/ubuntu.sources
if [ -f "$deb822" ] && [ ! -s "$deb822" ] \
   && [ "$(dpkg --print-architecture)" = amd64 ]; then
  codename=$(. /etc/os-release && echo "${VERSION_CODENAME:-}")
  if [ -z "$codename" ]; then
    echo "::error::$deb822 is empty and /etc/os-release has no VERSION_CODENAME to rebuild it from"
    exit 1
  fi
  if [ -s /etc/apt/apt-mirrors.txt ]; then
    archive_uri=mirror+file:/etc/apt/apt-mirrors.txt
  else
    archive_uri=http://azure.archive.ubuntu.com/ubuntu/
  fi
  echo "::warning::$deb822 is empty (actions/runner-images#15501); rewriting it for $codename from $archive_uri"
  "${sudo[@]}" tee "$deb822" > /dev/null <<EOF
Types: deb
URIs: $archive_uri
Suites: $codename $codename-updates $codename-backports
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://security.ubuntu.com/ubuntu/
Suites: $codename-security
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF
fi

sources=()
for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [ -f "$f" ] && grep -qE "$ubuntu_re" "$f" && sources+=("$f")
done
if [ ${#sources[@]} -eq 0 ]; then
  echo "no Ubuntu archive source to rotate; one attempt as configured"
  "${sudo[@]}" timeout "$update_timeout" apt-get "${apt_opts[@]}" update \
    && exec "${sudo[@]}" env DEBIAN_FRONTEND=noninteractive \
         timeout "$((download_timeout + install_timeout))" apt-get "${apt_opts[@]}" install -y "$@"
  exit 1
fi
# each attempt rewrites the sources from these originals
backup=$(mktemp -d)
for f in "${sources[@]}"; do cp "$f" "$backup/$(echo "$f" | tr / _)"; done

if [ -n "${APT_MIRRORS:-}" ]; then
  read -r -a candidates <<< "$APT_MIRRORS"
else
  candidates=()
  while read -r uri; do
    case "$uri" in
      mirror+file:*)
        while read -r entry _; do
          case "$entry" in ''|'#'*) ;; *) candidates+=("$entry") ;; esac
        done < "${uri#mirror+file:}" ;;
      *) candidates+=("$uri") ;;
    esac
  done < <(grep -hoE "$ubuntu_re" "${sources[@]}")
  candidates+=(http://azure.archive.ubuntu.com/ubuntu/ http://archive.ubuntu.com/ubuntu/)
fi
mirrors=()
for m in "${candidates[@]}"; do
  m="${m%/}"
  # the security host carries only the -security pockets
  [[ "$m" == *//security.ubuntu.com/* ]] && continue
  [[ " ${mirrors[*]:-} " == *" $m "* ]] || mirrors+=("$m")
done

n=${#mirrors[@]}
for i in "${!mirrors[@]}"; do
  m=${mirrors[$i]}
  echo "apt attempt $((i + 1))/$n: Ubuntu packages from $m"
  for f in "${sources[@]}"; do
    "${sudo[@]}" sed -E "s#$ubuntu_re#$m/#g" "$backup/$(echo "$f" | tr / _)" \
      | "${sudo[@]}" tee "$f" > /dev/null
  done
  # an install cut off by `timeout` can leave dpkg half done
  "${sudo[@]}" dpkg --configure -a || true
  if "${sudo[@]}" timeout "$update_timeout" apt-get "${apt_opts[@]}" update \
     && "${sudo[@]}" timeout "$download_timeout" \
          apt-get "${apt_opts[@]}" install -y --download-only "$@" \
     && "${sudo[@]}" env DEBIAN_FRONTEND=noninteractive timeout "$install_timeout" \
          apt-get "${apt_opts[@]}" install -y "$@"; then
    exit 0
  fi
  echo "::warning::apt with $m failed or timed out (update ${update_timeout}s, download ${download_timeout}s, install ${install_timeout}s limit)"
done
echo "::error::apt-get install $* failed with every mirror: ${mirrors[*]}"
exit 1
