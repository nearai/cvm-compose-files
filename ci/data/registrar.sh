#!/bin/sh
# Registers the ports of one serving instance with model-proxy while they answer, and unregisters them on stop.
# ROUTES has one route per line: `port tls_port model domain`. All routes are one instance.
PROXY_URL="https://completions.near.ai"
TOKEN="${MODEL_PROXY_TOKEN}"
INFERENCE_TOKEN="${PROXY_TOKEN}"

if [ -z "$TOKEN" ] || [ -z "$INFERENCE_TOKEN" ]; then
  echo "ERROR: MODEL_PROXY_TOKEN and PROXY_TOKEN are required for model-proxy registration"
  exit 1
fi

invalid_routes() {
  echo "ERROR: ROUTES: $1"
  exit 1
}

is_port() {
  case "$1" in
    "" | 0* | *[!0-9]* | ??????*) return 1 ;;
  esac
  [ "$1" -le 65535 ]
}

# The values go into JSON bodies, URLs and variable names, so each field has a fixed character set.
PORTS=
TLS_PORTS=
line=0
while read -r port tls_port model domain extra; do
  line=$((line + 1))
  [ -n "$port" ] || continue
  if [ -z "$domain" ] || [ -n "$extra" ]; then
    invalid_routes "line $line does not have four fields"
  fi
  if ! is_port "$port" || ! is_port "$tls_port"; then
    invalid_routes "line $line: ports must be numbers from 1 to 65535"
  fi
  case "$model" in
    *[!A-Za-z0-9._:/-]*) invalid_routes "line $line: the model has a character that is not allowed" ;;
  esac
  case "$domain" in
    *[!A-Za-z0-9.-]*) invalid_routes "line $line: the domain has a character that is not allowed" ;;
  esac
  case " $PORTS " in
    *" $port "*) invalid_routes "line $line repeats a port" ;;
  esac
  case " $TLS_PORTS " in
    *" $tls_port "*) invalid_routes "line $line repeats a TLS port" ;;
  esac
  PORTS="${PORTS:+$PORTS }$port"
  TLS_PORTS="${TLS_PORTS:+$TLS_PORTS }$tls_port"
  eval "TLS_$port=\$tls_port MODEL_$port=\$model DOMAIN_$port=\$domain"
done <<EOF
$ROUTES
EOF
[ -n "$PORTS" ] || invalid_routes "no route"

# Time of the last pass that left every port registered, 0 when there is none; the health check reads it.
STAMP=/tmp/registrar_registered
STATUS_FILE=/tmp/registrar_status
MAX_RETRIES=3
CHILD=
# /tmp survives a container restart.
echo 0 > "$STAMP"

for port in $PORTS; do
  eval "REG_$port=false; DROP_$port=0; FAILS_$port=0"
done
# Copies of one port's variables, filled by eval.
was=
registered=
drop=

routing_port_for() {
  eval "echo \"\$TLS_$1\""
}

model_for() {
  eval "echo \"\$MODEL_$1\""
}

domain_for() {
  eval "echo \"\$DOMAIN_$1\""
}

# Long commands run in the background so that a stop signal interrupts the wait at once.
run() {
  "$@" &
  CHILD=$!
  wait "$CHILD"
  run_status=$?
  CHILD=
  return "$run_status"
}

register_endpoint() {
  run curl -fsS --max-time 10 -X POST "$PROXY_URL/register/endpoint" \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d "{\"endpoint\":\"$1\",\"routing_port\":$2}"
}

unregister_endpoint() {
  echo "Unregistering endpoint $1"
  run curl -fsS --max-time 5 -X POST "$PROXY_URL/unregister/endpoint" \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d "{\"endpoint\":\"$1\"}"
}

register_model() {
  run curl -fsS --max-time 10 -X POST "$PROXY_URL/register/model" \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$1\",\"domain\":\"$2\"}"
}

# Retries until every port is unregistered or the given epoch second.
unregister_all_until() {
  left="$PORTS"
  while true; do
    failed=
    for port in $left; do
      unregister_endpoint "${HOST_IP}:$port" || failed="$failed $port"
    done
    left="$failed"
    [ -z "$left" ] && return 0
    echo "Unregister failed for ports$left"
    [ "$(date +%s)" -ge "$1" ] && return 1
    sleep 2
  done
}

# The second unregister follows one 30 s sync interval of the proxies.
cleanup() {
  trap '' TERM INT
  [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null
  echo 0 > "$STAMP"
  stopped_at=$(date +%s)
  echo "Stop requested, unregistering every port"
  unregister_all_until $((stopped_at + 20))
  sleep 35
  unregister_all_until $((stopped_at + 75))
  exit 0
}
trap cleanup TERM INT

# /healthz asks the proxy, and through it the router, whether the engines are up. It takes no place in the queue, so
# it tells a busy engine set from a dead one.
busy_or_down() {
  if run curl -fsS --connect-timeout 5 --max-time 10 -o /dev/null "http://${HOST_IP}:$1/healthz"; then
    echo "$2; /healthz is good, treating port $1 as alive but saturated"
    return 2
  fi
  echo "$2; /healthz of port $1 is not good"
  return 1
}

# 0: answers, 1: failing, 2: alive but saturated.
check_chat() {
  run curl -sS --connect-timeout 10 --max-time 45 -o /dev/null -w "%{http_code}" \
    -X POST "http://${HOST_IP}:$1/v1/chat/completions" \
    -H "Authorization: Bearer $INFERENCE_TOKEN" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$(model_for "$1")\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" > "$STATUS_FILE"
  curl_status=$?
  status=$(cat "$STATUS_FILE")
  if [ "$curl_status" -ne 0 ]; then
    case "$curl_status" in
      28|52|56)
        busy_or_down "$1" "Health probe hit backpressure (curl $curl_status)"
        return
        ;;
    esac
    echo "Health probe of port $1 failed with curl status $curl_status"
    return 1
  fi
  case "$status" in
    2*) return 0 ;;
    503)
      busy_or_down "$1" "Backend returned 503"
      return
      ;;
    *)
      echo "Backend of port $1 returned HTTP $status"
      return 1
      ;;
  esac
}

check_tls_route() {
  domain=$(domain_for "$1")
  tls_port=$(routing_port_for "$1")
  run curl -skS --connect-timeout 10 --max-time 20 -o /dev/null -w "%{http_code}" \
    --resolve "$domain:$tls_port:${HOST_IP}" \
    -H "Authorization: Bearer $INFERENCE_TOKEN" \
    "https://$domain:$tls_port/v1/models" > "$STATUS_FILE"
  case "$(cat "$STATUS_FILE")" in
    2*) return 0 ;;
    *)
      echo "TLS routing-port check failed for :$tls_port"
      return 1
      ;;
  esac
}

# Registers the port and its model. The endpoint counts as registered once model-proxy has it.
mark_registered() {
  if ! register_endpoint "${HOST_IP}:$1" "$(routing_port_for "$1")"; then
    echo "Endpoint registration of port $1 failed; retrying on the next loop"
    return 1
  fi
  eval "was=\$REG_$1; REG_$1=true"
  if ! register_model "$(model_for "$1")" "$(domain_for "$1")"; then
    echo "Model registration of port $1 failed; retrying on the next loop"
    return 1
  fi
  if [ "$was" = false ]; then
    echo "Registered ${HOST_IP}:$1"
  fi
}

# One look at a port. Succeeds when the port is registered after it.
tend() {
  check_chat "$1"
  answer=$?
  if [ "$answer" -ne 1 ] && ! check_tls_route "$1"; then
    answer=1
  fi
  eval "registered=\$REG_$1; fails=\$FAILS_$1"
  case "$answer" in
    0)
      eval "FAILS_$1=0; DROP_$1=0"
      mark_registered "$1"
      return
      ;;
    2)
      # Saturation keeps a registration and never starts one.
      eval "FAILS_$1=0"
      [ "$registered" = true ] || return 1
      echo "Keeping port $1 registered while its backend is saturated"
      mark_registered "$1"
      return
      ;;
  esac
  fails=$((fails + 1))
  eval "FAILS_$1=$fails"
  echo "Health check of port $1 failed ($fails in a row)"
  if [ "$registered" = true ] && [ "$fails" -ge "$MAX_RETRIES" ]; then
    echo "Retry limit reached for port $1"
    eval "REG_$1=false; DROP_$1=3"
    echo 0 > "$STAMP"
  fi
  return 1
}

echo "Probing ports $PORTS until they answer"
while true; do
  all=true
  for port in $PORTS; do
    tend "$port" || all=false
    eval "drop=\$DROP_$port"
    # Proxies copy endpoints from each other every 30 s, so one of them can bring a dropped port back.
    if [ "$drop" -gt 0 ]; then
      if unregister_endpoint "${HOST_IP}:$port"; then
        eval "DROP_$port=$((drop - 1))"
      else
        echo "Unregister of port $port failed; retrying on the next loop"
      fi
    fi
  done
  if [ "$all" = true ]; then
    date +%s > "$STAMP"
    run sleep 60
  else
    run sleep 30
  fi
done
