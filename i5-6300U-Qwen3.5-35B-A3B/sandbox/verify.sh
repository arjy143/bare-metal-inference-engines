#!/usr/bin/env bash
# Checks that the sandbox walls hold. Run after `docker compose up -d --build`.
# Each check prints PASS or FAIL; the exit status is the number of failures.
set -u
cd "$(dirname "$0")"
dc() { docker compose "$@"; }
fails=0
pass() { printf '  PASS  %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; fails=$((fails + 1)); }

# Runs a shell snippet in a throwaway agent container (same settings as the real one).
in_agent() { dc run --rm -T --no-deps --entrypoint bash agent -c "$1" 2>/dev/null; }
# expect_ok / expect_fail "description" "shell snippet"
expect_ok()   { if in_agent "$2" >/dev/null; then pass "$1"; else fail "$1"; fi; }
expect_fail() { if in_agent "$2" >/dev/null; then fail "$1"; else pass "$1"; fi; }

echo "== services"
# Every "must fail" check below would pass trivially if the container can't start.
if ! in_agent 'true'; then
  echo "  FAIL  cannot start the agent container; run: docker compose build agent"; exit 1
fi
for s in engine proxy; do
  if [ -n "$(dc ps -q --status running "$s")" ]; then pass "$s is running"; else fail "$s is running (try: docker compose up -d --build)"; fi
done

echo "== network layout"
proj=${COMPOSE_PROJECT_NAME:-ik-sandbox}
[ "$(docker network inspect -f '{{.Internal}}' "${proj}_sandbox" 2>/dev/null)" = "true" ] \
  && pass "sandbox network is internal (no route out)" || fail "sandbox network is internal (no route out)"
engine_nets=$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$(dc ps -q engine)" 2>/dev/null)
[ "$engine_nets" = "${proj}_sandbox " ] && pass "engine is only on the internal network" \
  || fail "engine is only on the internal network (has: $engine_nets)"

echo "== agent: identity and filesystem"
expect_ok   "runs as uid 1000, not root"            '[ "$(id -u)" = 1000 ]'
expect_ok   "has no capabilities"                   'grep -q "^CapEff:[[:space:]]*0*$" /proc/self/status'
expect_ok   "no_new_privs is set"                   'grep -q "^NoNewPrivs:[[:space:]]*1" /proc/self/status'
expect_fail "cannot write to the root filesystem"   'touch /etc/probe || touch /usr/probe || touch /opt/probe'
expect_ok   "can write to /work"                    'touch /work/.probe && rm /work/.probe'
expect_fail "cannot see the Docker socket"          'test -e /var/run/docker.sock || test -e /run/docker.sock'
expect_fail "cannot see the model or project"       'test -e /models || ls / | grep -qx Inference-Kernel-1'

echo "== agent: network"
expect_ok   "reaches the engine directly"           'curl -sf -m 10 http://engine:8080/health'
expect_fail "no direct internet (proxy bypassed)"   'curl -s -m 8 --noproxy "*" -o /dev/null https://example.com'
expect_fail "no direct internet by IP"              'curl -s -m 8 --noproxy "*" -o /dev/null http://1.1.1.1'
expect_fail "cannot resolve outside names (DNS)"    'getent hosts example.com'
expect_ok   "allowed domain works via proxy"        '[ "$(curl -s -m 20 -o /dev/null -w "%{http_code}" https://example.com)" = 200 ]'
expect_fail "other domains blocked by proxy"        'curl -sf -m 20 -o /dev/null https://www.wikipedia.org'
expect_fail "proxy refuses LAN / host addresses"    'curl -sf -m 10 -o /dev/null http://192.168.1.1/ || curl -sf -m 10 -o /dev/null http://172.17.0.1/'
expect_fail "proxy refuses cloud metadata address"  'curl -sf -m 10 -o /dev/null http://169.254.169.254/'
expect_fail "proxy refuses non-HTTP ports"          'curl -sf -m 10 -o /dev/null https://example.com:8443/'

echo
if [ "$fails" -eq 0 ]; then echo "all checks passed"; else echo "$fails check(s) FAILED"; fi
exit "$fails"
