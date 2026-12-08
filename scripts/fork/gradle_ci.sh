#!/usr/bin/env bash
# Keep Gradle, Kotlin, and lint workers within the hosted runner's memory budget.
set -euo pipefail

heap="${FORK_CI_HEAP:-4g}"
workers="${FORK_CI_WORKERS:-2}"
printf 'Fork CI: Gradle heap %s, Kotlin heap 2g, workers %s, parallel projects disabled\n' "$heap" "$workers"
free -m
df -h .

exec ./gradlew --no-daemon --no-parallel --max-workers="$workers" --console=plain \
  "-Dorg.gradle.jvmargs=-Xmx${heap} -XX:MaxMetaspaceSize=1g -Dfile.encoding=UTF-8" \
  '-Pkotlin.daemon.jvmargs=-Xmx2g -XX:MaxMetaspaceSize=1g' "$@"
