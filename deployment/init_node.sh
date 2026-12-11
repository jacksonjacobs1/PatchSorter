#!/usr/bin/env bash
# Host setup for a PatchSorter Ray cluster node.
# Ray runs this from initialization_commands, on the EC2 host, before it
# starts the ps container:
#
#   init_node.sh head     -> starts citus and makes it the Citus coordinator
#                            AND a worker (holds shards)
#   init_node.sh worker   -> starts citus, joins it to the coordinator
#                            (needs $RAY_HEAD_IP, which Ray sets on workers)
#
# Safe to rerun: every step checks before it changes anything.
set -euo pipefail

ROLE="${1:?usage: init_node.sh head|worker}"
DEPLOY="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="$DEPLOY/.env"   # the same file docker compose reads
set -a; . "$ENV_FILE"; set +a

log() { echo "[init_node:$ROLE] $*"; }

# This host's private IP: the source address it uses for outbound traffic.
private_ip() {
    ip -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}'
}

# Address of the Citus coordinator (the head's citus): this host on the
# head, $RAY_HEAD_IP on workers.
case "$ROLE" in
    head)   COORDINATOR=$(private_ip) ;;
    worker) COORDINATOR="${RAY_HEAD_IP:?RAY_HEAD_IP is not set; run this as a Ray worker init command}" ;;
    *)      echo "unknown role: $ROLE (expected head or worker)" >&2; exit 1 ;;
esac

# docker compose with the deployment's env file and compose file.
compose() {
    docker compose --env-file "$ENV_FILE" -f "$DEPLOY/docker-compose.yaml" "$@"
}

# Run SQL on the Citus coordinator (the head's citus), using the database
# settings from .env. The password comes from the .pgpass that start_citus
# writes. Usage: coordinator_sql "SQL"
coordinator_sql() {
    docker exec -u postgres citus psql -v ON_ERROR_STOP=1 -qAt \
        -h "$COORDINATOR" -p "$CITUS_HEAD_PORT" \
        -U "$CITUS_HEAD_USER" -d "$CITUS_HEAD_DB" \
        -c "$1"
}



# The citus service from docker-compose.yaml, using the pre-built image.
start_citus() {
    log "starting citus"
    compose pull citus
    compose up -d --no-build citus

    # Check over TCP so we don't catch postgres's temporary init-time server.
    until docker exec citus pg_isready -q -h 127.0.0.1 -p 5432; do sleep 2; done

    # Credentials Citus uses when nodes connect to each other.
    docker exec -u postgres citus sh -c \
        "umask 077; echo '*:*:*:$CITUS_HEAD_USER:$CITUS_HEAD_PASSWORD' > /var/lib/postgresql/.pgpass"
}

# Head: make this citus the coordinator, and let it hold shards too so it
# also does worker duty. (citus_set_coordinator_host tells Citus the address
# other nodes use to reach it.)
make_coordinator() {
    log "making $COORDINATOR:$CITUS_HEAD_PORT the coordinator (also holds shards)"
    coordinator_sql "
        SELECT citus_set_coordinator_host('$COORDINATOR', $CITUS_HEAD_PORT);
        SELECT citus_set_node_property('$COORDINATOR', $CITUS_HEAD_PORT, 'shouldhaveshards', true);
    " >/dev/null
}

# Worker: register this node's citus with the coordinator, once.
join_cluster() {
    local me
    me=$(private_ip)

    log "waiting for coordinator at $COORDINATOR:$CITUS_HEAD_PORT"
    until docker exec citus pg_isready -q -h "$COORDINATOR" -p "$CITUS_HEAD_PORT"; do sleep 3; done

    log "joining $me:$CITUS_HEAD_PORT to the coordinator"
    coordinator_sql "
        SELECT citus_add_node('$me', $CITUS_HEAD_PORT)
        WHERE NOT EXISTS (
            SELECT 1 FROM pg_dist_node
            WHERE nodename = '$me' AND nodeport = $CITUS_HEAD_PORT
        );" >/dev/null
}


start_citus
case "$ROLE" in
    head)   make_coordinator ;;
    worker) join_cluster ;;
esac
log "done"
