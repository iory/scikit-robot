#!/bin/bash
# apt-get update + install that moves on to the next Ubuntu mirror when one
# fails or stops answering, for the GitHub-hosted Ubuntu runners in test.yml.
#
#   .github/scripts/apt-install.sh [apt-get install option]... <package>...
#
# A runner on us-east-1.ec2.archive.ubuntu.com once got no answer for 49 of
# 671 packages, and a bare `apt-get install` sat on them for 30 minutes until
# the job was cancelled; archive.ubuntu.com and security.ubuntu.com did not
# answer either, while azure.archive.ubuntu.com did.  apt's own timeouts and
# its mirror+file method did not end that kind of stall in a local test, so
# each attempt here runs under `timeout`, and the next attempt points the
# Ubuntu sources (the security pocket included: every archive mirror carries
# it) at the next mirror.  `--error-on=any` makes `apt-get update` fail on an
# index it could not fetch instead of only warning, which would otherwise
# resurface as "Unable to locate package".  Other repositories
# (packages.ros.org) are left as they are.
#
# Environment:
#   APT_MIRRORS          mirrors to try, space separated (default: the
#                        runner's own, then Azure's, then Canonical's)
#   APT_UPDATE_TIMEOUT   seconds per `apt-get update` (default 300)
#   APT_INSTALL_TIMEOUT  seconds per `apt-get install` (default 1200)
set -u

if [ "$(id -u)" -eq 0 ]; then sudo=(); else sudo=(sudo); fi
update_timeout=${APT_UPDATE_TIMEOUT:-300}
install_timeout=${APT_INSTALL_TIMEOUT:-1200}
apt_opts=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30)
ubuntu_re='https?://[^ ]*(archive|security)\.ubuntu\.com/ubuntu/?'

sources=()
for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [ -f "$f" ] && grep -qE "$ubuntu_re" "$f" && sources+=("$f")
done
if [ ${#sources[@]} -eq 0 ]; then
  echo "::error::no Ubuntu apt sources found in /etc/apt"
  exit 1
fi
# each attempt rewrites the sources from these originals
backup=$(mktemp -d)
for f in "${sources[@]}"; do cp "$f" "$backup/$(echo "$f" | tr / _)"; done

if [ -n "${APT_MIRRORS:-}" ]; then
  read -r -a candidates <<< "$APT_MIRRORS"
else
  own=$(grep -hoE 'https?://[^ ]*archive\.ubuntu\.com/ubuntu/?' "${sources[@]}" | head -1)
  candidates=(${own:+"$own"} http://azure.archive.ubuntu.com/ubuntu/ http://archive.ubuntu.com/ubuntu/)
fi
mirrors=()
for m in "${candidates[@]}"; do
  m="${m%/}"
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
  if "${sudo[@]}" timeout "$update_timeout" apt-get "${apt_opts[@]}" update --error-on=any \
     && "${sudo[@]}" env DEBIAN_FRONTEND=noninteractive timeout "$install_timeout" \
          apt-get "${apt_opts[@]}" install -y "$@"; then
    exit 0
  fi
  echo "::warning::apt with $m failed or timed out (update ${update_timeout}s, install ${install_timeout}s limit)"
done
echo "::error::apt-get install $* failed with every mirror: ${mirrors[*]}"
exit 1
