#!/usr/bin/env bash
# Foreground LocalAI (Intel SYCL image) serving Gemma 4 12B and Breeze-ASR-25.
# Published on 127.0.0.1:8080 only. Stop with Ctrl+C.
#
#   start-localai.sh --install-backends   first run, or after changing a digest below
#   start-localai.sh [LocalAI arguments]  start the server; never downloads anything
#
# Environment:
#   MEETSCRIBE_LOCALAI_IMAGE            image to use instead of the pinned one
#   MEETSCRIBE_LOCALAI_BACKENDS_VOLUME  volume with the backends
#                                       (default meetscribe-localai-backends)
#   MEETSCRIBE_LOCALAI_HARDENING=off    keep Docker's default capabilities, allow new
#                                       privileges and mount the backends writable
#   MEETSCRIBE_DATA_DIR                 parent of the models directory
#
# Uploads are whole 16 kHz mono tracks (~115 MB per hour); LocalAI's default
# 15 MB limit rejects anything over ~7.8 minutes, so it is raised to 2048 MB.
# shellcheck disable=SC2030,SC2031 # settings are changed in $(…) for one printed command
set -euo pipefail

# Digests, because the latest-* tags move between major versions. These three belong
# together: change them in one go. docs/local-setup.md describes how to upgrade.
# localai/localai:v4.11.0-gpu-intel
default_image=localai/localai@sha256:151f929664e03b129cdb91f6bcba1def76a9733d22c35f66a3f026c67e386e7c
backend_repo=quay.io/go-skynet/local-ai-backends
# v4.11.0-gpu-intel-sycl-f16-whisper
whisper_digest=sha256:6a3c620db7ba4c92cb31dc4ff0fd9e8bd910ced0fb40bbc3ad5edfb33c036cea
# v4.11.0-gpu-intel-sycl-f16-llama-cpp
llama_digest=sha256:eb0c909e0e405c6a8111472f829e060955431fa47be97afd25adb178d538cd68
# Shared by earlier versions of this script with any other LocalAI container.
old_volume=local-ai-intel-backends

here="$(dirname "$(readlink -f "$0")")"
default_volume=meetscribe-localai-backends
default_data_dir="$HOME/.local/share/meetscribe"
image="${MEETSCRIBE_LOCALAI_IMAGE:-$default_image}"
volume="${MEETSCRIBE_LOCALAI_BACKENDS_VOLUME:-$default_volume}"
hardening_mode="${MEETSCRIBE_LOCALAI_HARDENING:-on}"
data_dir="${MEETSCRIBE_DATA_DIR:-$default_data_dir}"
models="$data_dir/models"

die() {
  printf 'start-localai.sh: %s\n' "$1" >&2
  shift
  [[ $# -eq 0 ]] || printf '%s\n' "$@" >&2
  exit 1
}

# Print a command that keeps the settings of this run, ready to paste into a shell.
# Usage: this_script --install-backends, or this_script [LocalAI arguments]
this_script() {
  printf '  '
  [[ "$image" == "$default_image" ]] || printf 'MEETSCRIBE_LOCALAI_IMAGE=%q ' "$image"
  [[ "$volume" == "$default_volume" ]] ||
    printf 'MEETSCRIBE_LOCALAI_BACKENDS_VOLUME=%q ' "$volume"
  [[ "$hardening_mode" == on ]] || printf 'MEETSCRIBE_LOCALAI_HARDENING=%q ' "$hardening_mode"
  [[ "$data_dir" == "$default_data_dir" ]] || printf 'MEETSCRIBE_DATA_DIR=%q ' "$data_dir"
  printf 'bash %q' "$0"
  [[ $# -eq 0 ]] || printf ' %q' "$@"
}

tty=()
[[ -t 0 && -t 1 ]] && tty=(-it)

# From reading the v4.11.0 source, not from a run on a GPU: the server only reads
# /backends, and Docker's default capabilities are not used for /dev/dri.
case "$hardening_mode" in
  on)
    hardening=(--security-opt no-new-privileges --cap-drop ALL)
    backends_mount="$volume:/backends:ro"
    ;;
  off)
    hardening=()
    backends_mount="$volume:/backends"
    ;;
  *) die "MEETSCRIBE_LOCALAI_HARDENING must be on or off." ;;
esac

docker version >/dev/null || die "Cannot reach the Docker daemon."

install_backend() { # digest, name, alias
  echo "Installing $2 into the volume $volume" >&2
  docker run --rm "${tty[@]}" "${hardening[@]}" \
    -v "$volume:/backends" --entrypoint /local-ai "$image" \
    backends install "$backend_repo@$1" "$2" "$3"
}

if [[ "${1:-}" == --install-backends ]]; then
  [[ $# -eq 1 ]] || die "--install-backends takes no further arguments."
  install_backend "$whisper_digest" intel-sycl-f16-whisper whisper
  install_backend "$llama_digest" intel-sycl-f16-llama-cpp llama-cpp
  printf 'Done. Start the server with:\n%s\n' "$(this_script)" >&2
  exit 0
fi

args=("$@")
needs_install() {
  local hint=()
  if [[ "$volume" != "$old_volume" ]] && docker volume inspect "$old_volume" >/dev/null 2>&1; then
    hint=(
      "Earlier versions used the volume $old_volume, which other LocalAI containers may"
      "also write to. Reinstalling is safer than copying. To use it anyway for now, run:"
      "$(volume="$old_volume" && this_script "${args[@]}")"
    )
  fi
  die "$1" "Nothing was downloaded. To install (about 600 MB of backends, plus the" \
    "LocalAI image of about 4.6 GB if it is not here yet), run:" \
    "$(this_script --install-backends)" "${hint[@]}"
}

[[ -d "$models" ]] || die "Models directory not found: $models" \
  "Create it and put the weights there first; docs/local-setup.md describes how."
while IFS= read -r name; do
  [[ -e "$models/$name" ]] ||
    echo "start-localai.sh: $models/$name is missing; its model will not work." >&2
done < <(sed -n 's/^    model: //p' "$here/localai-models.yaml")
docker image inspect "$image" >/dev/null 2>&1 || needs_install "Image not found locally: $image"
docker volume inspect "$volume" >/dev/null 2>&1 || needs_install "Volume not found: $volume"

mounts=(
  -v "$backends_mount"
  -v "$models:/models:ro"
  -v "$here/localai-models.yaml:/configuration/meetscribe-models.yaml:ro"
)

# Look inside the volume, and check that root without capabilities can read the
# files: it cannot read another user's file that has mode 0600.
# shellcheck disable=SC2016 # expanded by the shell in the container
check='
for name in intel-sycl-f16-whisper intel-sycl-f16-llama-cpp; do
  [ -x "/backends/$name/run.sh" ] || echo "missing $name"
done
[ -r /configuration/meetscribe-models.yaml ] || echo "unreadable localai-models.yaml"
if [ -r /models ] && [ -x /models ]; then
  for path in /models/*; do
    [ ! -e "$path" ] || [ -r "$path" ] || echo "unreadable $path"
  done
else
  echo "unreadable /models"
fi
'
report="$(docker run --rm --pull never --network none "${hardening[@]}" "${mounts[@]}" \
  --entrypoint /bin/sh "$image" -c "$check")" ||
  die "The check container failed. If the message above is about privileges, try:" \
    "$(hardening_mode=off && this_script "$@")"

if grep -q '^unreadable ' <<<"$report"; then
  die "The container cannot read these files:" "$(grep '^unreadable ' <<<"$report")" \
    "/models is $models. Make them readable (chmod a+r, and a+rx for the directory)," \
    "or run without the restrictions:" "$(hardening_mode=off && this_script "$@")"
fi
if grep -qx 'missing intel-sycl-f16-whisper' <<<"$report"; then
  needs_install "The volume $volume has no intel-sycl-f16-whisper backend."
fi
if grep -qx 'missing intel-sycl-f16-llama-cpp' <<<"$report"; then
  echo "start-localai.sh: no llama-cpp backend in $volume; only transcription will work." >&2
fi

# oneDNN matmul aborts with "could not create a memory object" on Arc B390
# (LocalAI v4.11.0 SYCL whisper backend), so it is off unless overridden.
export GGML_SYCL_ENABLE_DNN="${GGML_SYCL_ENABLE_DNN:-0}"
# Forward GGML_SYCL_* tuning variables from the host.
sycl_env=()
while IFS= read -r name; do sycl_env+=(-e "$name"); done < <(compgen -e | grep '^GGML_SYCL_' || true)

# The API has no key, so limit what a web page or another local program can do with it:
# - LocalAI allows every CORS origin unless LOCALAI_CORS is true and a list is set.
# - DISABLE_GALLERY_ENDPOINT removes the routes that install or change models and
#   backends; DISABLE_WEBUI removes the web UI's copies of them.
# - DISABLE_MCP removes /api/cors-proxy, which fetches URLs for the caller.
# Empty galleries stop the index download at startup and the upgrade check every 6 hours.
exec docker run --rm --pull never "${tty[@]}" --name meetscribe-localai \
  --device /dev/dri \
  "${hardening[@]}" \
  -p 127.0.0.1:8080:8080 \
  -e LOCALAI_FORCE_META_BACKEND_CAPABILITY=intel \
  -e ZES_ENABLE_SYSMAN=1 \
  -e LOCALAI_SINGLE_ACTIVE_BACKEND="${LOCALAI_SINGLE_ACTIVE_BACKEND:-false}" \
  -e LOCALAI_DISABLE_WEBUI=true \
  -e LOCALAI_CORS=true \
  -e LOCALAI_CORS_ALLOW_ORIGINS=http://127.0.0.1:8080 \
  -e LOCALAI_DISABLE_GALLERY_ENDPOINT=true \
  -e LOCALAI_DISABLE_MCP=true \
  -e LOCALAI_GALLERIES='[]' \
  -e LOCALAI_BACKEND_GALLERIES='[]' \
  -e LOCALAI_AUTOLOAD_GALLERIES=false \
  -e LOCALAI_AUTOLOAD_BACKEND_GALLERIES=false \
  -e LOCALAI_UPLOAD_LIMIT="${LOCALAI_UPLOAD_LIMIT:-2048}" \
  "${sycl_env[@]}" \
  "${mounts[@]}" \
  -e LOCALAI_MODELS_CONFIG_FILE=/configuration/meetscribe-models.yaml \
  "$image" "$@"
