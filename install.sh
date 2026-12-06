#!/usr/bin/env bash
#
# Installs the xmatch-rs binary for the current platform from GitHub releases.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/sdss/xmatch-rs/main/install.sh | bash
#
# Environment variables:
#   XMATCH_RS_VERSION      Release tag to install (e.g. 0.1.0). Defaults to the latest release.
#   XMATCH_RS_INSTALL_DIR  Directory where the binary is installed. Defaults to ~/.local/bin.
#
# Arguments passed to the script (curl ... | bash -s -- --version 0.1.0 --dir /opt/bin)
# take precedence over the environment variables.

set -euo pipefail

REPO="sdss/xmatch-rs"
BIN_NAME="xmatch-rs"

VERSION="${XMATCH_RS_VERSION:-latest}"
INSTALL_DIR="${XMATCH_RS_INSTALL_DIR:-$HOME/.local/bin}"

err() {
    echo "error: $*" >&2
    exit 1
}

info() {
    echo "$*" >&2
}

while [ $# -gt 0 ]; do
    case "$1" in
        -v | --version)
            VERSION="${2:?missing value for $1}"
            shift 2
            ;;
        -d | --dir)
            INSTALL_DIR="${2:?missing value for $1}"
            shift 2
            ;;
        -h | --help)
            echo "Usage: install.sh [--version TAG] [--dir INSTALL_DIR]"
            exit 0
            ;;
        *)
            err "unknown argument: $1"
            ;;
    esac
done

detect_target() {
    local os arch

    os="$(uname -s)"
    arch="$(uname -m)"

    case "$arch" in
        x86_64 | amd64) arch="x86_64" ;;
        aarch64 | arm64) arch="aarch64" ;;
        *) err "unsupported architecture: $arch" ;;
    esac

    case "$os" in
        Linux) os="unknown-linux-gnu" ;;
        Darwin)
            os="apple-darwin"
            # Prefer the native binary when running under Rosetta.
            if [ "$arch" = "x86_64" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
                arch="aarch64"
            fi
            ;;
        *) err "unsupported operating system: $os" ;;
    esac

    echo "${arch}-${os}"
}

download() {
    local url="$1" dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$dest" "$url"
    else
        err "either curl or wget is required"
    fi
}

verify_checksum() {
    local archive="$1" checksum_file="$2" expected actual

    expected="$(awk '{print $1}' "$checksum_file")"

    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$archive" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$archive" | awk '{print $1}')"
    else
        info "warning: no sha256 tool found, skipping checksum verification"
        return 0
    fi

    [ "$expected" = "$actual" ] || err "checksum mismatch (expected $expected, got $actual)"
}

main() {
    local target archive base_url tmp

    target="$(detect_target)"
    archive="${BIN_NAME}-${target}.tar.gz"

    if [ "$VERSION" = "latest" ]; then
        base_url="https://github.com/${REPO}/releases/latest/download"
    else
        base_url="https://github.com/${REPO}/releases/download/${VERSION}"
    fi

    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT

    info "Downloading ${BIN_NAME} (${VERSION}) for ${target}..."
    download "${base_url}/${archive}" "${tmp}/${archive}" ||
        err "failed to download ${base_url}/${archive}"

    if download "${base_url}/${archive}.sha256" "${tmp}/${archive}.sha256" 2>/dev/null; then
        verify_checksum "${tmp}/${archive}" "${tmp}/${archive}.sha256"
    else
        info "warning: checksum file not found, skipping verification"
    fi

    tar -xzf "${tmp}/${archive}" -C "$tmp"

    mkdir -p "$INSTALL_DIR"
    install -m 755 "${tmp}/${BIN_NAME}" "${INSTALL_DIR}/${BIN_NAME}"

    info "Installed ${BIN_NAME} to ${INSTALL_DIR}/${BIN_NAME}"

    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *) info "note: ${INSTALL_DIR} is not in your PATH. Add it with:
    export PATH=\"${INSTALL_DIR}:\$PATH\"" ;;
    esac
}

main
