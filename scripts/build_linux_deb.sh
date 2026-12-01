#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(sed -nE 's/^version = "([^"]+)"$/\1/p' "${ROOT}/pyproject.toml" | head -n 1)"
if [[ -z "${VERSION}" ]]; then
  echo "Could not read the project version from pyproject.toml." >&2
  exit 1
fi
ARCH="$(dpkg --print-architecture)"
if [[ "${ARCH}" != "amd64" ]]; then
  echo "This release builder currently targets Debian/Ubuntu amd64; detected ${ARCH}." >&2
  exit 2
fi
STAGE="${ROOT}/build/deb/sonar2d-generator"
OUT="${ROOT}/dist"
rm -rf "${STAGE}"
mkdir -p "${STAGE}/DEBIAN" "${STAGE}/opt/sonar2d-generator" \
  "${STAGE}/usr/bin" "${STAGE}/usr/lib/sonar2d-generator" \
  "${STAGE}/usr/share/sonar2d-generator" "${STAGE}/usr/share/applications" \
  "${STAGE}/usr/share/icons/hicolor/scalable/apps" "${STAGE}/usr/share/metainfo" \
  "${STAGE}/usr/share/sonar2d-generator/wheels"

# Build the app wheel during package creation so first-run pip never needs to
# generate metadata inside the root-owned /opt source tree.
python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "${STAGE}/usr/share/sonar2d-generator/wheels" "${ROOT}"

# Copy source without developer caches, generated exports, or downloaded weights.
tar -C "${ROOT}" \
  --exclude='./.git' --exclude='./.venv' --exclude='./venv' \
  --exclude='./build' --exclude='./dist' --exclude='./*.egg-info' \
  --exclude='./.pytest_cache' --exclude='*/__pycache__' --exclude='*.pyc' \
  --exclude='./outputs/*' --exclude='*.mp4' --exclude='*.gif' \
  --exclude='*.zip' --exclude='./models' --exclude='./checkpoints' \
  -cf - . | tar -C "${STAGE}/opt/sonar2d-generator" -xf -

install -m 755 "${ROOT}/packaging/linux/sonar2d-generator" "${STAGE}/usr/bin/sonar2d-generator"
install -m 755 "${ROOT}/packaging/linux/sonar2d-generator-setup" "${STAGE}/usr/bin/sonar2d-generator-setup"
install -m 644 "${ROOT}/setup_runtime.py" "${STAGE}/usr/lib/sonar2d-generator/setup_runtime.py"
install -m 644 "${ROOT}/packaging/linux/sonar2d-generator.desktop" \
  "${STAGE}/usr/share/applications/com.starfallsstudios.Sonar2DGenerator.desktop"
install -m 644 "${ROOT}/share/icons/hicolor/scalable/apps/com.starfallsstudios.Sonar2DGenerator.svg" \
  "${STAGE}/usr/share/icons/hicolor/scalable/apps/com.starfallsstudios.Sonar2DGenerator.svg"
install -m 644 "${ROOT}/packaging/linux/com.starfallsstudios.Sonar2DGenerator.metainfo.xml" \
  "${STAGE}/usr/share/metainfo/com.starfallsstudios.Sonar2DGenerator.metainfo.xml"
mkdir -p "${STAGE}/usr/share/doc/sonar2d-generator"
install -m 644 "${ROOT}/packaging/linux/copyright" "${STAGE}/usr/share/doc/sonar2d-generator/copyright"
install -m 644 "${ROOT}/README.md" "${STAGE}/usr/share/doc/sonar2d-generator/README.md"
install -m 644 "${ROOT}/LICENSE-CODE" "${STAGE}/usr/share/doc/sonar2d-generator/LICENSE-CODE"
install -m 644 "${ROOT}/LICENSE-ASSETS" "${STAGE}/usr/share/doc/sonar2d-generator/LICENSE-ASSETS"
install -m 644 "${ROOT}/NOTICE.md" "${STAGE}/usr/share/doc/sonar2d-generator/NOTICE.md"
install -m 644 "${ROOT}/CHANGELOG.md" "${STAGE}/usr/share/doc/sonar2d-generator/CHANGELOG.md"
install -m 644 "${ROOT}/RELEASE_AUDIT.md" "${STAGE}/usr/share/doc/sonar2d-generator/RELEASE_AUDIT.md"
printf '%s\n' "${VERSION}" > "${STAGE}/usr/share/sonar2d-generator/version"

sed -e "s/^Version:.*/Version: ${VERSION}-1/" \
    -e "s/^Architecture:.*/Architecture: ${ARCH}/" \
    "${ROOT}/packaging/linux/DEBIAN/control" > "${STAGE}/DEBIAN/control"
install -m 755 "${ROOT}/packaging/linux/DEBIAN/postinst" "${STAGE}/DEBIAN/postinst"
install -m 755 "${ROOT}/packaging/linux/DEBIAN/prerm" "${STAGE}/DEBIAN/prerm"
chmod 755 "${STAGE}/DEBIAN"; chmod g-s "${STAGE}/DEBIAN"

mkdir -p "${OUT}"
PACKAGE="${OUT}/sonar2d-generator_${VERSION}_${ARCH}.deb"
rm -f "${PACKAGE}"
dpkg-deb --build --root-owner-group "${STAGE}" "${PACKAGE}"
echo "Built ${PACKAGE}"
dpkg-deb --info "${PACKAGE}"
