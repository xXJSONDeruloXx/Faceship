#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
package=org/faceship/content
javac --release 8 -d "$scratch/classes" "$root/src/$package/ContentStager.java"
javac --release 11 -cp "$scratch/classes" -d "$scratch/classes" "$root/tests/$package/ContentStagerTest.java"
java -cp "$scratch/classes" org.faceship.content.ContentStagerTest "$scratch"
sdk=${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}
if [[ -n "$sdk" ]]; then
    javac --release 8 -cp "$sdk/platforms/android-35/android.jar:$scratch/classes" \
        -d "$scratch/classes" "$root/src/$package/DocumentTree.java"
    echo "Android document-tree adapter compiled against API 35."
fi
