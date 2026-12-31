#!/usr/bin/env bash
# install.sh — One-liner & scriptable native Linux onboarding for NimbleChonk.
# Quick install: curl -fsSL https://raw.githubusercontent.com/hamb1y/nimblechonk/main/install.sh | bash
# Installs the prebuilt release binary by default (no compiler needed).
# Usage: ./install.sh [--models 1,2|base,heretic,3bpw|skip] [--active base|heretic|3bpw]
#                     [--models-dir DIR] [--setup-pi] [--tune] [--fastfiles] [--jobs N]
#                     [--version TAG] [--from-source]
set -euo pipefail

REPO="${NC_REPO:-hamb1y/nimblechonk}"
INSTALL_DIR="${NC_INSTALL_DIR:-$HOME/nimblechonk}"
# ROOT is the install/support directory (contains bin/nimblechonk, LICENSE, config/).
ROOT="$INSTALL_DIR"
# When run from a local checkout, prefer its config/scripts over fetching from GitHub.
SCRIPT_SRC="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SRC" && -f "$SCRIPT_SRC" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_SRC")" && pwd)"
else
  SCRIPT_DIR=""
fi

# Detect interactive terminal even when invoked via `curl ... | bash`
TTY_IN=""
if [[ -t 0 ]]; then
  TTY_IN="/dev/stdin"
elif [[ -r /dev/tty ]]; then
  TTY_IN="/dev/tty"
fi
SETUP_PI=0
RUN_TUNE=0
BUILD_FASTFILES=0
FROM_SOURCE=0
BUILD_JOBS=6
MODELS_ARG=""
ACTIVE_ARG=""
AUTO_UPDATE_ARG=""
EXTENDED_TELEM_ARG=""
VERSION_ARG="${NC_VERSION:-}"
MODELS_DIR="${NC_MODELS_DIR:-$HOME/models}"

# Model catalog: key | display_label | hf_repo | dir_name | config_model_name | size_note
MODEL_KEYS=("base" "heretic" "3bpw")
MODEL_LABELS=(
  "Base (MXFP4)"
  "Abliterated (Heretic, Temporary)"
  "3bpw (Quantized, Experimental)"
)
# Primary pre-packed .ncxmodel HF repos (auto-used once published; falls back to upstream safetensors if empty)
MODEL_NCX_REPOS=(
  "Hamb1y/NemoChonk-Nano-95B-A7B-Base-NCX"
  "Hamb1y/NemoChonk-Nano-95B-A7B-Heretic-NCX"
  ""
)
MODEL_NCX_DIRS=(
  "nemochonk-nano-base-mxfp4.ncxmodel"
  "heretic-mxfp4.ncxmodel"
  ""
)
MODEL_REPOS=(
  "mistralai/NemoChonk-Nano-95B-A7B-Preview"
  "synthetic0x/NemoChonk-Nano-95B-A7B-Heretic"
  "spiritbuun/NemoChonk-Nano-95B-A7B-EXL3-KFC-3.27bpw"
)
MODEL_DIRS=(
  "nemochonk-nano-base-mxfp4"
  "heretic-mxfp4"
  "nemochonk-nano-3bpw-exl3"
)
MODEL_NAMES=(
  "mistral-5-nano-mxfp4"
  "mistral-5-nano-heretic-mxfp4"
  "mistral-5-nano-3bpw-experimental"
)
MODEL_NOTES=(
  "~59 GiB | Official native MXFP4 (Mistral-native safetensors)"
  "~59 GiB | Subspace-protected abliterated native MXFP4"
  "~38.3 GiB | EXL3-KFC 3.00 bpw routed MoE (3.27 physical bpw, Med KLD 0.0030; experimental)"
)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models)     MODELS_ARG="${2:-}"; shift 2 ;;
    --active)     ACTIVE_ARG="${2:-}"; shift 2 ;;
    --models-dir) MODELS_DIR="${2:-$HOME/models}"; shift 2 ;;
    --auto-update) AUTO_UPDATE_ARG="${2:-}"; shift 2 ;;
    --extended-telemetry) EXTENDED_TELEM_ARG="${2:-}"; shift 2 ;;
    --setup-pi)   SETUP_PI=1; shift ;;
    --tune)       RUN_TUNE=1; shift ;;
    --fastfiles)  BUILD_FASTFILES=1; shift ;;
    --jobs|-j)    BUILD_JOBS="${2:-6}"; shift 2 ;;
    --version)    VERSION_ARG="${2:-}"; shift 2 ;;
    --from-source) FROM_SOURCE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Downloads the prebuilt NimbleChonk release binary (default), links ~/.local/bin/nimblechonk,
lets you install one or multiple models, and configures ~/.config/nimblechonk/config.yaml.

Options:
  --version TAG     Release tag to install (default: latest GitHub release, e.g. v1.4.0)
  --from-source     Build from a local/source checkout instead of downloading a release binary
  --models LIST     Models to download (comma-separated keys or numbers: 1|base, 2|heretic, 3|3bpw, all, or skip)
  --active MODEL    Set active model in config.yaml (1|base, 2|heretic, 3|3bpw)
  --models-dir DIR  Directory where models are stored (default: ~/models)
  --auto-update VAL Enable or disable startup auto-updates (yes|no)
  --extended-telemetry VAL Enable or disable opt-in extended telemetry (yes|no)
  --setup-pi        Configure Pi coding agent (~/.pi/agent/models.json) for http://127.0.0.1:4001/v1
  --tune            Apply safe Linux low-latency limits, performance governor, and IRQ steering (sudo)
  --fastfiles       Build compact AVX-512 experts2.ncx arena into data/ (requires source build + ~95 GB temp space)
  --jobs, -j N      Parallel Ninja build jobs for --from-source (default: 6)
EOF
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

# Expand leading ~ in MODELS_DIR
MODELS_DIR="${MODELS_DIR/#\~/$HOME}"

key_to_idx() {
  local tok="${1,,}"
  case "$tok" in
    1|base|mxfp4) echo 0 ;;
    2|heretic|abliterated|ablit) echo 1 ;;
    3|3bpw|quant|quantized|experimental|exl3) echo 2 ;;
    *) echo -1 ;;
  esac
}

ncx_repo_ready() {
  local repo="${MODEL_NCX_REPOS[$1]}"
  [[ -z "$repo" ]] && return 1
  python3 - "$repo" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
url = f"https://huggingface.co/api/models/{sys.argv[1]}"
with urllib.request.urlopen(url, timeout=5) as r:
    files = {s.get("rfilename", "") for s in json.loads(r.read().decode()).get("siblings", [])}
sys.exit(0 if ("manifest.ncxmodel" in files and "experts2.ncx" in files) else 1)
PY
}

model_installed_dir() {
  local ncx_d="${MODEL_NCX_DIRS[$1]}"
  if [[ -n "$ncx_d" && -f "$MODELS_DIR/$ncx_d/manifest.ncxmodel" && -f "$MODELS_DIR/$ncx_d/experts2.ncx" ]]; then
    echo "$MODELS_DIR/$ncx_d"
    return 0
  fi
  local raw_d="$MODELS_DIR/${MODEL_DIRS[$1]}"
  if [[ -f "$raw_d/params.json" ]] && compgen -G "$raw_d/*.safetensors" >/dev/null 2>&1; then
    echo "$raw_d"
    return 0
  fi
  return 1
}

model_installed() {
  model_installed_dir "$1" >/dev/null 2>&1
}

download_hf_repo() {
  local repo="$1"
  local dest="$2"
  mkdir -p "$dest"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$dest"
  elif python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    python3 - "$repo" "$dest" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PY
  else
    echo "ERROR: No Hugging Face downloader found (hf, huggingface-cli, or python3 huggingface_hub)." >&2
    echo "Install with: pip install -U huggingface_hub" >&2
    return 1
  fi
}

update_yaml_active_model() {
  local cfg_file="$1"
  local ckpt_path="$2"
  local model_name="$3"
  python3 - "$cfg_file" "$ckpt_path" "$model_name" <<'PY'
import pathlib, re, sys

cfg_path = pathlib.Path(sys.argv[1])
ckpt_val = sys.argv[2]
name_val = sys.argv[3]
lines = cfg_path.read_text().splitlines(keepends=True)

in_model = False
set_ckpt = False
set_name = False
out = []
for line in lines:
    stripped = line.strip()
    if stripped and not stripped.startswith("#") and not line.startswith(" "):
        in_model = (stripped == "model:")
    if in_model:
        if re.match(r"^\s+checkpoint\s*:", line):
            out.append(f'  checkpoint: "{ckpt_val}"\n')
            set_ckpt = True
            continue
        if re.match(r"^\s+name\s*:", line):
            out.append(f'  name: "{name_val}"\n')
            set_name = True
            continue
    out.append(line)

if not set_ckpt or not set_name:
    # Fallback: prepend model block if missing
    prefix = ["model:\n"]
    if not set_ckpt:
        prefix.append(f'  checkpoint: "{ckpt_val}"\n')
    if not set_name:
        prefix.append(f'  name: "{name_val}"\n')
    out = prefix + out

cfg_path.write_text("".join(out))
PY
}

update_yaml_bool_setting() {
  local cfg_file="$1"
  local section="$2"
  local key="$3"
  local val="$4"
  python3 - "$cfg_file" "$section" "$key" "$val" <<'PY'
import pathlib, re, sys

cfg_path = pathlib.Path(sys.argv[1])
section = sys.argv[2]
key = sys.argv[3]
val = sys.argv[4]
lines = cfg_path.read_text().splitlines(keepends=True) if cfg_path.exists() else []

in_sec = False
seen_sec = False
replaced = False
out = []
for line in lines:
    stripped = line.strip()
    if stripped and not stripped.startswith("#") and not line.startswith(" "):
        if in_sec and not replaced:
            out.append(f"  {key}: {val}\n")
            replaced = True
        in_sec = (stripped == f"{section}:")
        if in_sec:
            seen_sec = True
    if in_sec and re.match(rf"^\s+{re.escape(key)}\s*:", line):
        out.append(f"  {key}: {val}\n")
        replaced = True
        continue
    out.append(line)

if in_sec and not replaced:
    out.append(f"  {key}: {val}\n")
    replaced = True
if not seen_sec:
    if out and not out[-1].endswith("\n"):
        out[-1] += "\n"
    out.append(f"\n{section}:\n  {key}: {val}\n")

cfg_path.write_text("".join(out))
PY
}

RAW_BASE="https://raw.githubusercontent.com/${REPO}/main"
RELEASES_BASE="https://github.com/${REPO}/releases/download"

fetch_stdout() {
  local url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- "$url"
  else
    echo "ERROR: curl or wget is required to download release files." >&2
    return 1
  fi
}

download_file() {
  local url="$1" dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --progress-bar -o "$dest" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --show-progress -O "$dest" "$url"
  else
    echo "ERROR: curl or wget is required to download release files." >&2
    return 1
  fi
}

echo "==> Checking prerequisites..."
if [[ "$FROM_SOURCE" -eq 1 ]]; then
  for cmd in g++ cmake ninja git python3; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "ERROR: missing required tool '$cmd'" >&2
      exit 1
    fi
    echo "  [ok] $cmd: $(command -v "$cmd")"
  done

  if pkg-config --exists liburing 2>/dev/null || [[ -f /usr/include/liburing.h ]]; then
    echo "  [ok] liburing detected"
  else
    echo "ERROR: liburing headers not found." >&2
    echo "  Arch:   sudo pacman -S liburing libpng libjpeg-turbo libwebp" >&2
    echo "  Ubuntu: sudo apt install liburing-dev libpng-dev libjpeg-dev libwebp-dev" >&2
    echo "  Fedora: sudo dnf install liburing-devel libpng-devel libjpeg-turbo-devel libwebp-devel" >&2
    exit 1
  fi

  for hdr in png.h jpeglib.h webp/decode.h; do
    if [[ -f "/usr/include/$hdr" || -f "/usr/local/include/$hdr" ]]; then
      echo "  [ok] $hdr detected (CPU vision)"
    else
      echo "ERROR: missing image decoder header '/usr/include/$hdr' (needed for native CPU vision)." >&2
      echo "  Arch:   sudo pacman -S libpng libjpeg-turbo libwebp" >&2
      echo "  Ubuntu: sudo apt install libpng-dev libjpeg-dev libwebp-dev" >&2
      echo "  Fedora: sudo dnf install libpng-devel libjpeg-turbo-devel libwebp-devel" >&2
      exit 1
    fi
  done
else
  if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: missing required tool 'python3'" >&2
    exit 1
  fi
  echo "  [ok] python3: $(command -v python3)"
  if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
    echo "ERROR: curl or wget is required to download the release binary." >&2
    exit 1
  fi
  for cmd in tar xz; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "ERROR: missing required tool '$cmd' (needed to unpack the release archive)" >&2
      exit 1
    fi
  done

  if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "ERROR: prebuilt binaries are currently available for Linux x86_64 only (detected $(uname -s) $(uname -m))." >&2
    echo "       Use --from-source or grab the Windows zip from the GitHub release page." >&2
    exit 1
  fi

  MISSING_LIBS=()
  if command -v ldconfig >/dev/null 2>&1; then
    LDC_CACHE="$(ldconfig -p 2>/dev/null || true)"
    for lib in liburing libpng libjpeg libwebp; do
      if grep -q "$lib" <<<"$LDC_CACHE"; then
        echo "  [ok] $lib runtime detected"
      else
        MISSING_LIBS+=("$lib")
      fi
    done
  else
    echo "  [warn] ldconfig not found; cannot verify runtime libraries"
  fi
  if [[ "${#MISSING_LIBS[@]}" -gt 0 ]]; then
    echo "ERROR: missing runtime libraries: ${MISSING_LIBS[*]}" >&2
    echo "  Arch:   sudo pacman -S liburing libpng libjpeg-turbo libwebp" >&2
    echo "  Ubuntu: sudo apt install liburing2 libpng16-16 libjpeg-turbo8 libwebp7" >&2
    echo "  Fedora: sudo dnf install liburing libpng libjpeg-turbo libwebp" >&2
    exit 1
  fi
fi

if grep -qw avx512_vnni /proc/cpuinfo 2>/dev/null; then
  echo "  [ok] CPU AVX-512 detected"
elif grep -qw avx_vnni /proc/cpuinfo 2>/dev/null; then
  echo "  [ok] CPU AVX-VNNI detected"
elif grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
  echo "  [ok] CPU AVX2 detected"
else
  echo "  [warn] AVX2 not detected — NimbleChonk needs an x86-64-v3 processor (AVX2, FMA, BMI2)."
fi

if [[ -e /usr/lib/x86_64-linux-gnu/libcuda.so.1 || -e /usr/lib/libcuda.so.1 || -e /usr/lib64/libcuda.so.1 ]]; then
  echo "  [ok] CUDA driver (libcuda.so.1) detected"
else
  echo "  [warn] libcuda.so.1 not found in standard paths (CPU-only tests still work)."
fi

TEMPLATE_SRC=""
if [[ "$FROM_SOURCE" -eq 1 ]]; then
  if [[ -z "$SCRIPT_DIR" || ! -f "$SCRIPT_DIR/CMakeLists.txt" ]]; then
    if [[ -d "$INSTALL_DIR/.git" ]]; then
      echo "==> Updating existing NimbleChonk checkout in $INSTALL_DIR..."
      git -C "$INSTALL_DIR" pull --ff-only
    else
      echo "==> Cloning NimbleChonk into $INSTALL_DIR..."
      git clone "https://github.com/${REPO}.git" "$INSTALL_DIR"
    fi
    SCRIPT_DIR="$INSTALL_DIR"
  fi
  echo "==> Configuring & building NimbleChonk from source (CMake + Ninja, -j${BUILD_JOBS})..."
  cmake -S "$SCRIPT_DIR" -B "$INSTALL_DIR/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build "$INSTALL_DIR/build" -j"${BUILD_JOBS}"
  mkdir -p "$INSTALL_DIR/bin"
  install -m 0755 "$INSTALL_DIR/build/nimblechonk" "$INSTALL_DIR/bin/nimblechonk"
  TEMPLATE_SRC="$SCRIPT_DIR/config/nimblechonk.example.yaml"
else
  TAG="$VERSION_ARG"
  if [[ -z "$TAG" ]]; then
    echo "==> Checking latest NimbleChonk release..."
    TAG="$(fetch_stdout "https://api.github.com/repos/${REPO}/releases/latest" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("tag_name",""))')"
    if [[ -z "$TAG" ]]; then
      echo "ERROR: could not determine the latest release tag from GitHub." >&2
      exit 1
    fi
  fi
  [[ "$TAG" == v* ]] || TAG="v${TAG}"
  ASSET="nimblechonk-${TAG}-linux-x86_64.tar.xz"
  URL="${RELEASES_BASE}/${TAG}/${ASSET}"
  echo "==> Downloading NimbleChonk ${TAG} prebuilt binary (${ASSET})..."
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  download_file "$URL" "$TMP_DIR/$ASSET"
  if fetch_stdout "${RELEASES_BASE}/${TAG}/SHA256SUMS" > "$TMP_DIR/SHA256SUMS" 2>/dev/null; then
    if (cd "$TMP_DIR" && grep -E "[[:space:]]${ASSET}\$" SHA256SUMS | sha256sum -c -); then
      echo "  [ok] SHA256 verified"
    else
      echo "ERROR: SHA256 verification failed for $ASSET" >&2
      exit 1
    fi
  else
    echo "  [warn] SHA256SUMS not published for ${TAG}; skipping checksum verification"
  fi
  tar -xJf "$TMP_DIR/$ASSET" -C "$TMP_DIR"
  mkdir -p "$INSTALL_DIR/bin" "$INSTALL_DIR/config"
  install -m 0755 "$TMP_DIR/nimblechonk" "$INSTALL_DIR/bin/nimblechonk"
  if [[ -f "$TMP_DIR/LICENSE" ]]; then
    cp -f "$TMP_DIR/LICENSE" "$INSTALL_DIR/LICENSE"
  fi
  if [[ -f "$TMP_DIR/NOTICE" ]]; then
    cp -f "$TMP_DIR/NOTICE" "$INSTALL_DIR/NOTICE"
  fi
  if [[ -n "$SCRIPT_DIR" && -f "$SCRIPT_DIR/config/nimblechonk.example.yaml" ]]; then
    TEMPLATE_SRC="$SCRIPT_DIR/config/nimblechonk.example.yaml"
  else
    echo "==> Fetching default config template..."
    fetch_stdout "${RAW_BASE}/config/nimblechonk.example.yaml" > "$INSTALL_DIR/config/nimblechonk.example.yaml"
    TEMPLATE_SRC="$INSTALL_DIR/config/nimblechonk.example.yaml"
  fi
  rm -rf "$TMP_DIR"
  trap - EXIT
fi

echo "==> Installing symlink ~/.local/bin/nimblechonk..."
mkdir -p "$HOME/.local/bin"
ln -sf "$INSTALL_DIR/bin/nimblechonk" "$HOME/.local/bin/nimblechonk"

CFG_DIR="$HOME/.config/nimblechonk"
CFG_FILE="$CFG_DIR/config.yaml"
if [[ ! -f "$CFG_FILE" ]]; then
  echo "==> Writing default config to $CFG_FILE..."
  mkdir -p "$CFG_DIR"
  cp "$TEMPLATE_SRC" "$CFG_FILE"
else
  echo "  [ok] Keeping existing $CFG_FILE"
fi

# ------------------------------------------------------------------------------
# Multi-model selection, download & active config setup
# ------------------------------------------------------------------------------
SELECTED_INDICES=()
parse_model_list() {
  local raw="$1"
  local cleaned="${raw//,/ }"
  for tok in $cleaned; do
    local ltok="${tok,,}"
    if [[ "$ltok" == "skip" || "$ltok" == "none" ]]; then
      SELECTED_INDICES=()
      return 0
    elif [[ "$ltok" == "a" || "$ltok" == "all" ]]; then
      SELECTED_INDICES=(0 1 2)
      return 0
    fi
    local idx
    idx="$(key_to_idx "$ltok")"
    if [[ "$idx" -lt 0 ]]; then
      echo "ERROR: unknown model option '$tok' (use 1/base, 2/heretic, 3/3bpw, all, or skip)" >&2
      exit 1
    fi
    local dup=0
    for s in "${SELECTED_INDICES[@]:-}"; do
      [[ "$s" == "$idx" ]] && dup=1
    done
    [[ "$dup" -eq 0 ]] && SELECTED_INDICES+=("$idx")
  done
}

if [[ -n "$MODELS_ARG" ]]; then
  parse_model_list "$MODELS_ARG"
elif [[ -n "$TTY_IN" ]]; then
  echo ""
  echo "==> Model Selection (install directory: $MODELS_DIR)"
  for i in 0 1 2; do
    status_tag=""
    if model_installed "$i"; then
      status_tag=" [installed]"
    fi
    printf "  [%d] %-34s %s%s\n" "$((i + 1))" "${MODEL_LABELS[$i]}" "${MODEL_NOTES[$i]}" "$status_tag"
    printf "      Repo: %s\n" "${MODEL_REPOS[$i]}"
  done
  echo ""
  read -r -p "Select one or more models to install (e.g. 1,2 | 'all' | Enter to skip download): " user_sel <"$TTY_IN"
  if [[ -n "${user_sel// /}" ]]; then
    parse_model_list "$user_sel"
  fi
fi

for idx in "${SELECTED_INDICES[@]:-}"; do
  [[ -z "$idx" ]] && continue
  if ncx_repo_ready "$idx"; then
    repo_use="${MODEL_NCX_REPOS[$idx]}"
    dest="$MODELS_DIR/${MODEL_NCX_DIRS[$idx]}"
    echo ""
    echo "==> Installing [${MODEL_LABELS[$idx]}] (.ncxmodel pre-packed) -> $dest"
  else
    repo_use="${MODEL_REPOS[$idx]}"
    dest="$MODELS_DIR/${MODEL_DIRS[$idx]}"
    echo ""
    echo "==> Installing [${MODEL_LABELS[$idx]}] -> $dest"
  fi
  if [[ "$idx" -eq 2 ]]; then
    echo "  [note] 3bpw (Quantized, Experimental) downloads EXL3-KFC (3.00 bpw routed MoE / 3.27 physical bpw)."
    echo "         Native MXFP4 (Base or Heretic) is recommended for full NimbleChonk speed today;"
    echo "         EXL3-KFC 3bpw checkpoint support in NimbleChonk is experimental."
  fi
  download_hf_repo "$repo_use" "$dest"
  echo "  [ok] Downloaded ${MODEL_LABELS[$idx]} to $dest"
done

# Collect available/installed models so the user can pick the active model in config.yaml
AVAILABLE_INDICES=()
for i in 0 1 2; do
  if model_installed "$i"; then
    AVAILABLE_INDICES+=("$i")
  else
    for s in "${SELECTED_INDICES[@]:-}"; do
      if [[ "$s" == "$i" ]]; then
        AVAILABLE_INDICES+=("$i")
        break
      fi
    done
  fi
done

CHOSEN_ACTIVE=-1
if [[ -n "$ACTIVE_ARG" ]]; then
  CHOSEN_ACTIVE="$(key_to_idx "$ACTIVE_ARG")"
  if [[ "$CHOSEN_ACTIVE" -lt 0 ]]; then
    echo "ERROR: unknown --active model '$ACTIVE_ARG' (use base, heretic, or 3bpw)" >&2
    exit 1
  fi
elif [[ "${#AVAILABLE_INDICES[@]}" -eq 1 && "${#SELECTED_INDICES[@]}" -gt 0 ]]; then
  CHOSEN_ACTIVE="${AVAILABLE_INDICES[0]}"
elif [[ "${#AVAILABLE_INDICES[@]}" -gt 0 && -n "$TTY_IN" ]]; then
  echo ""
  echo "==> Select active model for $CFG_FILE:"
  for pos in "${!AVAILABLE_INDICES[@]}"; do
    i="${AVAILABLE_INDICES[$pos]}"
    printf "  [%d] %-34s (%s/%s)\n" "$((pos + 1))" "${MODEL_LABELS[$i]}" "$MODELS_DIR" "${MODEL_DIRS[$i]}"
  done
  read -r -p "Active model [1-${#AVAILABLE_INDICES[@]}, Enter to keep current config]: " act_sel <"$TTY_IN"
  if [[ -n "${act_sel// /}" ]]; then
    if [[ "$act_sel" =~ ^[0-9]+$ ]] && (( act_sel >= 1 && act_sel <= ${#AVAILABLE_INDICES[@]} )); then
      CHOSEN_ACTIVE="${AVAILABLE_INDICES[$((act_sel - 1))]}"
    else
      tmp_idx="$(key_to_idx "$act_sel")"
      if [[ "$tmp_idx" -ge 0 ]]; then
        CHOSEN_ACTIVE="$tmp_idx"
      else
        echo "  [warn] Invalid selection '$act_sel'; keeping existing model in $CFG_FILE"
      fi
    fi
  fi
fi

if [[ "$CHOSEN_ACTIVE" -ge 0 ]]; then
  if active_dir="$(model_installed_dir "$CHOSEN_ACTIVE")"; then
    :
  elif [[ -n "${MODEL_NCX_DIRS[$CHOSEN_ACTIVE]}" ]] && ncx_repo_ready "$CHOSEN_ACTIVE"; then
    active_dir="$MODELS_DIR/${MODEL_NCX_DIRS[$CHOSEN_ACTIVE]}"
  else
    active_dir="$MODELS_DIR/${MODEL_DIRS[$CHOSEN_ACTIVE]}"
  fi
  active_name="${MODEL_NAMES[$CHOSEN_ACTIVE]}"
  update_yaml_active_model "$CFG_FILE" "$active_dir" "$active_name"
  echo "  [ok] Active model set in $CFG_FILE: ${MODEL_LABELS[$CHOSEN_ACTIVE]} ($active_dir)"
fi

if [[ "$RUN_TUNE" -eq 1 ]]; then
  echo "==> Running scripts/tune-linux.sh (sudo)..."
  TUNE_SCRIPT="$INSTALL_DIR/scripts/tune-linux.sh"
  if [[ -n "$SCRIPT_DIR" && -f "$SCRIPT_DIR/scripts/tune-linux.sh" ]]; then
    TUNE_SCRIPT="$SCRIPT_DIR/scripts/tune-linux.sh"
  elif [[ ! -f "$TUNE_SCRIPT" ]]; then
    mkdir -p "$INSTALL_DIR/scripts"
    fetch_stdout "${RAW_BASE}/scripts/tune-linux.sh" > "$TUNE_SCRIPT"
  fi
  sudo bash "$TUNE_SCRIPT"
fi

if [[ "$BUILD_FASTFILES" -eq 1 ]]; then
  if [[ ! -x "$INSTALL_DIR/build/xf_expfile2" ]]; then
    echo "ERROR: --fastfiles requires a --from-source build (build/xf_expfile2 not found)." >&2
    exit 1
  fi
  echo "==> Building compact AVX-512 experts2.ncx arena..."
  mkdir -p "$INSTALL_DIR/data"
  CKPT=$(python3 -c 'import os,re,pathlib; m=re.search(r"checkpoint:\s*\"([^\"]+)\"", pathlib.Path("'"$CFG_FILE"'").read_text()); print(os.path.expanduser(m.group(1) if m else "~/models/heretic-mxfp4"))')
  NC_CKPT="$CKPT" "$INSTALL_DIR/build/xf_expfile2" build --out "$INSTALL_DIR/data/experts2.ncx"
  echo "  [ok] Built $INSTALL_DIR/data/experts2.ncx"
fi

if [[ "$SETUP_PI" -eq 1 ]]; then
  PI_DIR="$HOME/.pi/agent"
  PI_MODELS="$PI_DIR/models.json"
  mkdir -p "$PI_DIR"
  ACTIVE_MODEL_ID=$(python3 -c 'import re,pathlib; m=re.search(r"^\s+name:\s*\"([^\"]+)\"", pathlib.Path("'"$CFG_FILE"'").read_text(), re.M); print(m.group(1) if m else "mistral-5-nano-heretic-mxfp4")')
  echo "==> Configuring Pi agent provider for NimbleChonk (http://127.0.0.1:4001/v1, model=$ACTIVE_MODEL_ID)..."
  python3 - "$PI_MODELS" "$ACTIVE_MODEL_ID" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
model_id = sys.argv[2]
data = json.loads(p.read_text()) if p.exists() else {}
providers = data.setdefault("providers", {})
providers["nimblechonk"] = {
    "baseUrl": "http://127.0.0.1:4001/v1",
    "api": "openai-completions",
    "apiKey": "local",
    "models": [{
        "id": model_id,
        "name": f"Mistral 5 Nano ({model_id})",
        "reasoning": True,
        "thinkingLevelMap": {
            "minimal": None,
            "low": "low",
            "medium": None,
            "high": "high",
            "xhigh": None,
            "max": "max",
        },
        "input": ["text", "image"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 524288,
        "maxTokens": 32768,
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": True,
            "thinkingFormat": "openai",
            "supportsUsageInStreaming": True,
            "supportsFinishReason": True,
            "maxTokensField": "max_completion_tokens",
            "supportsMidConvoSystemMessages": False,
            "requiresAssistantAfterToolResult": False,
            "requiresNonNullAssistantContent": True,
            "supportsStrictMode": False,
        },
    }],
}
p.write_text(json.dumps(data, indent=2) + "\n")
print(f"  [ok] Updated {p}")
PY
fi

echo ""
# ------------------------------------------------------------------------------
# Installation ID + Auto-Update & Extended Telemetry Setup
# ------------------------------------------------------------------------------
IID_PATH="$CFG_DIR/installation_id"
if [[ ! -s "$IID_PATH" ]]; then
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 24 > "$IID_PATH"
  else
    python3 -c 'import secrets; print(secrets.token_hex(24))' > "$IID_PATH"
  fi
  chmod 600 "$IID_PATH" 2>/dev/null || true
fi

AUTO_UPDATE_VAL=""
if [[ -n "$AUTO_UPDATE_ARG" ]]; then
  case "${AUTO_UPDATE_ARG,,}" in
    y|yes|true|on|1) AUTO_UPDATE_VAL="true" ;;
    n|no|false|off|0) AUTO_UPDATE_VAL="false" ;;
    *) echo "ERROR: --auto-update must be yes or no" >&2; exit 1 ;;
  esac
elif [[ -n "$TTY_IN" ]]; then
  echo "==> Updates"
  read -r -p "Auto update (this is recommended)? [Y/n]: " au_ans <"$TTY_IN"
  if [[ -z "${au_ans// /}" || "${au_ans,,}" == y* ]]; then
    AUTO_UPDATE_VAL="true"
  else
    AUTO_UPDATE_VAL="false"
  fi
fi
if [[ -n "$AUTO_UPDATE_VAL" ]]; then
  update_yaml_bool_setting "$CFG_FILE" "updates" "auto_update" "$AUTO_UPDATE_VAL"
  echo "  [ok] updates.auto_update = $AUTO_UPDATE_VAL"
fi

EXT_TELEM_VAL=""
if [[ -n "$EXTENDED_TELEM_ARG" ]]; then
  case "${EXTENDED_TELEM_ARG,,}" in
    y|yes|true|on|1) EXT_TELEM_VAL="true" ;;
    n|no|false|off|0) EXT_TELEM_VAL="false" ;;
    *) echo "ERROR: --extended-telemetry must be yes or no" >&2; exit 1 ;;
  esac
elif [[ -n "$TTY_IN" ]]; then
  echo ""
  echo "==> Telemetry Preferences"
  echo "  Basic adoption stats (random install ID, DAU/WAU/MAU, daily token totals; no IPs retained)"
  echo "  help measure real usage (run with --offline to disable outbound network calls)."
  echo "  Optional extended telemetry also shares engine version, hardware, speeds, sanitized errors, and public fork status."
  read -r -p "Enable optional extended telemetry? [Y/n]: " et_ans <"$TTY_IN"
  if [[ -z "${et_ans// /}" || "${et_ans,,}" == y* ]]; then
    EXT_TELEM_VAL="true"
  else
    echo ""
    echo "Are you sure? Pick one:"
    echo "  [1] IM A SELFISH MEANIE AND I WANT TO OPT OUT OF IMPROVING THE EXPERIENCE FOR ME AND EVERYONE ELSE"
    echo "  [2] I WANT TELEMETRY"
    read -r -p "Choice [1/2]: " et_confirm <"$TTY_IN"
    if [[ "${et_confirm// /}" == "1" ]]; then
      EXT_TELEM_VAL="false"
    else
      EXT_TELEM_VAL="true"
    fi
  fi
fi
if [[ -n "$EXT_TELEM_VAL" ]]; then
  update_yaml_bool_setting "$CFG_FILE" "telemetry" "extended" "$EXT_TELEM_VAL"
  echo "  [ok] telemetry.extended = $EXT_TELEM_VAL"
fi

echo ""
echo "NimbleChonk installed successfully!"
echo "  Binary:  ~/.local/bin/nimblechonk -> $INSTALL_DIR/bin/nimblechonk"
echo "  Config:  $CFG_FILE"
echo "  Console: http://127.0.0.1:4001/  (JSON stats: /api/stats)"
echo "  Start:   nimblechonk serve"
