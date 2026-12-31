# Download helpers shared by the examples' get_assets.sh scripts. Source it, don't run it:
#   source "$SCRIPT_DIR/../common/download.sh"
#
# Rules every get_assets.sh follows with these helpers:
#   - only fetch what is missing; never build anything
#   - check the server first; when it cannot be reached (no internet), print the links and
#     the folder to put each file in, and carry on without an error
#   - write to <file>.part and rename when complete, so a broken download never looks finished
# Environment: SDK_URL  download server (default https://sdk.deepx.ai), e.g. a local mirror

SDK_URL="${SDK_URL:-https://sdk.deepx.ai}"
DX_MODEL_URL="$SDK_URL/modelzoo/q-lite-dxnn/2_5_0"   # + /<model>.dxnn

# dl_reachable URL -> 0 when URL answers 200 (one request, 10 s at most)
dl_reachable() {
    if command -v curl >/dev/null 2>&1; then
        [ "$(curl -sIL -o /dev/null -w '%{http_code}' --connect-timeout 5 --max-time 10 "$1" 2>/dev/null)" = "200" ]
    elif command -v wget >/dev/null 2>&1; then
        wget -q --spider --timeout=10 --tries=1 "$1"
    else
        echo "        neither curl nor wget is installed" >&2
        return 1
    fi
}

# dl_file URL DEST
dl_file() {
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 2 --connect-timeout 10 -# -o "$2.part" "$1"
    else
        wget -q --show-progress --tries=3 --timeout=30 -O "$2.part" "$1"
    fi
    mv "$2.part" "$2"
}

# dl_extract URL DIR: a .tar.gz streamed into tar (the archive itself is never stored)
dl_extract() {
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 2 --connect-timeout 10 -# "$1" | tar xz --strip-components=1 -C "$2"
    else
        wget -q --show-progress --tries=3 --timeout=30 -O - "$1" | tar xz --strip-components=1 -C "$2"
    fi
}

# dl_models DIR NAME.dxnn... : the missing models from the DEEPX model zoo into DIR
dl_models() {
    local dir="$1" m missing=()
    shift
    for m in "$@"; do [ -f "$dir/$m" ] || missing+=("$m"); done
    if [ ${#missing[@]} -eq 0 ]; then
        echo "        present: $*"
        return 0
    fi
    if ! dl_reachable "$DX_MODEL_URL/${missing[0]}"; then
        echo "        $SDK_URL is not reachable (no internet?). Download these into $dir/ :"
        for m in "${missing[@]}"; do echo "          $DX_MODEL_URL/$m"; done
        return 0
    fi
    mkdir -p "$dir"
    for m in "${missing[@]}"; do
        echo "        $m"
        dl_file "$DX_MODEL_URL/$m" "$dir/$m"
    done
    echo "        downloaded: ${missing[*]}"
}

# dl_archive URL DIR WHAT : a .tar.gz extracted into DIR (offline: prints the link + tar command)
dl_archive() {
    local url="$1" dir="$2" what="$3"
    if ! dl_reachable "$url"; then
        echo "        $SDK_URL is not reachable (no internet?). $what: $url"
        echo "          mkdir -p $dir && tar xzf $(basename "$url") --strip-components=1 -C $dir"
        return 0
    fi
    mkdir -p "$dir"
    echo "        downloading and extracting $url"
    dl_extract "$url" "$dir"
}
