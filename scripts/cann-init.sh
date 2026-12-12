#!/bin/sh
# Optional local-only import into an empty Docker volume. No host device is needed.
set -eu
cd /usr/local/Ascend
case "${CANN_ROOT:?CANN_ROOT is required}" in
    /usr/local/Ascend/cann-[0-9]*) ;;
    *) echo 'Use an absolute /usr/local/Ascend/cann-<version> directory' >&2; exit 2 ;;
esac
test -f "$CANN_ROOT/set_env.sh"
volume=/destination
if test -n "$(ls -A "$volume")"; then
    echo 'The CANN volume must be empty. Choose a new volume for a different runtime.' >&2
    exit 1
fi
mkdir "$volume/driver"
cp -a "$CANN_ROOT" "$volume/"
ln -s "$CANN_ROOT" "$volume/cann"
if test -d ascend-toolkit; then
    cp -a ascend-toolkit "$volume/"
fi
echo "Imported $CANN_ROOT into the local Docker volume."
