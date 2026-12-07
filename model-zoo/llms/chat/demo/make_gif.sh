#!/bin/sh
# Records a scenario with a chat built by llms.py chat and renders the GIF:
#   chat/demo/make_gif.sh BUILD_DIR [SCENARIO [GIF]]
# BUILD_DIR holds ./chat and model.bin (model-zoo/llms/out/<model>).
# record.py needs a pty (on Windows Cygwin's python3), render_gif.py Pillow
# (PYTHON=..., default python3). CHAT_ARGS go to ./chat.
set -e
native() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
absolute() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
DEMO=$(cd "$(dirname "$0")" && pwd)
BUILD=$(cd "${1:?usage: make_gif.sh BUILD_DIR [SCENARIO [GIF]]}" && pwd)
SCENARIO=$(absolute "${2:-$DEMO/scenario.txt}")
GIF=$(absolute "${3:-$DEMO/demo.gif}")
CAST=${GIF%.gif}.cast
cd "$BUILD"
# shellcheck disable=SC2086
python3 "$DEMO/record.py" "$CAST" --scenario "$SCENARIO" -- ./chat ${CHAT_ARGS:---seed 7 -n 256}
"${PYTHON:-python3}" "$(native "$DEMO/render_gif.py")" "$(native "$CAST")" "$(native "$GIF")"
