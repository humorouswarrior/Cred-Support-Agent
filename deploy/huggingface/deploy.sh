#!/usr/bin/env bash
# Deploy the public demo to a Hugging Face Docker Space.
#
#   HF_TOKEN_FILE=~/.config/cred-demo/hf_token GROQ_KEY_FILE=~/.config/cred-demo/groq_key \
#       deploy/huggingface/deploy.sh <hf-user>/<space-name>
#
# What it does:
#   1. creates the Space (Docker SDK, public) if it does not exist;
#   2. stores GROQ_API_KEY as a Space *secret* (never in the repository) and the
#      backend and demo settings as Space variables;
#   3. assembles the Space from the committed files of this repository (git archive
#      HEAD, so nothing uncommitted or ignored is published), adds the Space card
#      (README.md with the YAML header) and a Dockerfile that serves the API on 7860;
#   4. pushes it; Hugging Face then builds the image and starts it.
#
# Settings (env, with defaults):
#   CRED_GROQ_MODEL=openai/gpt-oss-120b        the Response Composer
#   CRED_GROQ_AGENT_MODEL=openai/gpt-oss-20b   the Retrieval and Lookup agents
#   CRED_LLM_DEADLINE=25                       seconds before the mock fallback answers
#   CRED_DEMO_GLOBAL_PER_DAY=300               questions per day, all visitors together
# Groq's free tier allows 8,000 tokens per minute and 1,000 requests per day per model,
# so the crew is split across two models and the daily cap stays below the request limit.
# Without GROQ_KEY_FILE the Space runs on the deterministic mock LLM alone.
#
# Neither token ever appears on a command line: curl reads the header from a private
# file, git gets the token from an askpass helper, Python reads the files itself.
set -euo pipefail

space="${1:?usage: deploy.sh <hf-user>/<space-name>}"
model="${CRED_GROQ_MODEL:-openai/gpt-oss-120b}"
agent_model="${CRED_GROQ_AGENT_MODEL:-openai/gpt-oss-20b}"
deadline="${CRED_LLM_DEADLINE:-25}"
global_cap="${CRED_DEMO_GLOBAL_PER_DAY:-300}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
: "${HF_TOKEN_FILE:?set HF_TOKEN_FILE to a file holding a write token}"
api=https://huggingface.co/api
work="$(mktemp -d)"; askpass="$(mktemp)"; headers="$(mktemp)"
trap 'rm -rf "$work" "$askpass" "$headers"' EXIT
chmod 600 "$headers"
printf 'Authorization: Bearer %s\nContent-Type: application/json\n' "$(tr -d '[:space:]' < "$HF_TOKEN_FILE")" > "$headers"

hf() {  # method, path, [json body]
  curl -fsS -X "$1" "$api$2" -H @"$headers" ${3:+--data-binary "$3"}
}
json() { python3 -c 'import json,sys; print(json.dumps(dict(zip(sys.argv[1::2], sys.argv[2::2]))))' "$@"; }

if [[ -n "$(git -C "$repo" status --porcelain)" ]]; then
  echo "note: uncommitted changes are NOT deployed (the Space is built from HEAD)" >&2
fi

name="${space#*/}"
if hf GET "/spaces/$space" >/dev/null 2>&1; then
  echo "space $space exists"
else
  hf POST /repos/create "$(python3 -c 'import json,sys; print(json.dumps({"type":"space","name":sys.argv[1],"sdk":"docker","private":False}))' "$name")" >/dev/null
  echo "created space $space"
fi

settings=("CRED_PUBLIC_DEMO=1" "CRED_DEMO_GLOBAL_PER_DAY=$global_cap")
if [[ -n "${GROQ_KEY_FILE:-}" ]]; then
  python3 - "$space" "$HF_TOKEN_FILE" "$GROQ_KEY_FILE" <<'EOF'
import json, sys, urllib.request
space, tokenfile, keyfile = sys.argv[1:4]
token, key = open(tokenfile).read().strip(), open(keyfile).read().strip()
req = urllib.request.Request(f"https://huggingface.co/api/spaces/{space}/secrets", method="POST",
                             data=json.dumps({"key": "GROQ_API_KEY", "value": key}).encode(),
                             headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
urllib.request.urlopen(req).read()
print("secret GROQ_API_KEY set")
EOF
  settings+=("CRED_LLM_BACKEND=groq/$model" "CRED_LLM_AGENT_BACKEND=groq/$agent_model"
             "CRED_LLM_FALLBACK=mock" "CRED_LLM_DEADLINE=$deadline")
else
  settings+=("CRED_LLM_BACKEND=mock")
fi
for kv in "${settings[@]}"; do
  hf POST "/spaces/$space/variables" "$(json key "${kv%%=*}" value "${kv#*=}")" >/dev/null
done
echo "variables: ${settings[*]}"

git -C "$repo" archive HEAD | tar -x -C "$work"
cp "$here/README.space.md" "$work/README.md"
cat >> "$work/Dockerfile" <<'EOF'

# --- Hugging Face Space: serve the API and demo page on the port Spaces expect ---
EXPOSE 7860
CMD ["uvicorn", "cred_support_agent.api:app", "--host", "0.0.0.0", "--port", "7860"]
EOF
rm -rf "$work/deploy"
cd "$work"
git init -q -b main
git -c user.name=deploy -c user.email=deploy@localhost add -A
git -c user.name=deploy -c user.email=deploy@localhost commit -q -m "Deploy $(git -C "$repo" rev-parse --short HEAD) from GitHub"
printf '#!/bin/sh\ntr -d "[:space:]" < %q\n' "$HF_TOKEN_FILE" > "$askpass"; chmod 700 "$askpass"
GIT_ASKPASS="$askpass" GIT_TERMINAL_PROMPT=0 git -c credential.helper= \
  push -q --force "https://hf-user@huggingface.co/spaces/$space" main
user="${space%%/*}"
echo "pushed: https://huggingface.co/spaces/$space (build log there; app at https://${user,,}-${name,,}.hf.space)"
