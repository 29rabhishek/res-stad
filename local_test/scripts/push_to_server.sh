#!/usr/bin/env bash
# Copy the source tree to the IIT server, excluding checkpoints, caches,
# environments and data (~11 MB instead of 32 GB).
#
#   ./local_test/scripts/push_to_server.sh ab_students@172.18.40.113
#   SSH_PORT=22 ./local_test/scripts/push_to_server.sh ...   (default port is 555)
#   ./local_test/scripts/push_to_server.sh ab_students@172.18.40.XX /DATA/EEG-MTP/Abhishek-new
#
# Add --dry-run as the last argument to preview without transferring.
set -euo pipefail

# Accept --dry-run in ANY position, not only third.  Passing it second used
# to be silently taken as the destination directory.
DRY=""
ARGS=()
for a in "$@"; do
  case "$a" in
    --dry-run|-n) DRY="--dry-run" ;;
    *) ARGS+=("$a") ;;
  esac
done
REMOTE="${ARGS[0]:?usage: ./push_to_server.sh user@host [dest_dir] [--dry-run]}"
DEST="${ARGS[1]:-/DATA/EEG-MTP/Abhishek-new}"

cd "$(dirname "$0")/../.."
EXCLUDES="local_test/scripts/rsync_excludes.txt"

echo "source : $PWD"
echo "target : $REMOTE:$DEST"
echo

# Reachability test at the TCP level only.  Do NOT use `ssh -o BatchMode=yes`
# here: BatchMode disables password prompts, so it reports failure for anyone
# who authenticates with a password rather than a key -- which looks
# identical to the host being down.
HOSTPART="${REMOTE##*@}"
PORT="${SSH_PORT:-555}"   # the lab server's SSH port
if ! (exec 3<>"/dev/tcp/$HOSTPART/$PORT") 2>/dev/null; then
  echo "Cannot reach $HOSTPART:$PORT." >&2
  echo >&2
  echo "172.18.x.x is a private address, so you must be on the IIT network" >&2
  echo "or its VPN. If VS Code Remote-SSH is connected right now, the host IS" >&2
  echo "reachable from that process -- check whether it uses a host alias or a" >&2
  echo "jump host from ~/.ssh/config rather than the bare IP:" >&2
  echo "    grep -B1 -A6 -i '172.18' ~/.ssh/config" >&2
  exit 1
fi
echo "Host reachable. You may be prompted for your password."
echo

ssh -p "$PORT" "$REMOTE" "mkdir -p '$DEST'"

rsync -avz --human-readable --progress ${DRY} -e "ssh -p $PORT" \
      --exclude-from="$EXCLUDES" \
      ./ "$REMOTE:$DEST/"

if [ -n "$DRY" ]; then
  echo; echo "Dry run only -- nothing transferred."
  exit 0
fi

echo
echo "Transferred. On the server:"
echo
echo "    cd $DEST"
echo "    SEED4_BASE_DIR=/DATA/EEG-MTP/seed4 ./local_test/scripts/run_smoke.sh"
echo
echo "The smoke test prints the median samples per trial. Expect ~24,000"
echo "(= 120 s at 200 Hz). If it reports ~47,104 the data is 512 Hz and the"
echo "pipeline constants must be reverted -- it prints instructions if so."
