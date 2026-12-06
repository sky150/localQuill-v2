#!/bin/sh
set -e
# The LLM server URLs come from .env. Inside the container, localhost is the container itself,
# so a localhost URL is pointed at the Docker host instead; any other host (a LAN address of
# a GPU machine, say) is kept. Unset URLs fall back to the Docker host.
to_docker_host() {
    printf '%s' "$1" | sed -E 's#//(localhost|127\.0\.0\.1)([:/]|$)#//host.docker.internal\2#'
}
OLLAMA_URL=$(to_docker_host "${OLLAMA_URL:-http://host.docker.internal:11434}")
LMSTUDIO_URL=$(to_docker_host "${LMSTUDIO_URL:-http://host.docker.internal:1234/v1}")
export OLLAMA_URL LMSTUDIO_URL
echo "LLM servers: OLLAMA_URL=$OLLAMA_URL LMSTUDIO_URL=$LMSTUDIO_URL"

# The guardrail classifier is loaded from the local cache only. Fetch it on first start
# (the cache is a volume, so later starts skip the download). Never block startup on it:
# without the model the guardrails fall back to regexes and log a warning.
if [ "${GUARDRAIL_CLASSIFIER:-true}" != "false" ] && [ "${USE_GUARDRAILS:-true}" != "false" ]; then
    python -m src.guardrails.download || echo "WARNING: guardrail model download failed; classifier disabled"
fi
exec "$@"
