#!/usr/bin/env bash
# Deploy (or update) the public demo on a fresh Ubuntu VM, e.g. an Oracle Cloud
# Always Free instance. Run from your machine:
#
#   GROQ_KEY_FILE=~/.config/cred-demo/groq_key deploy/vm/deploy.sh ubuntu@203.0.113.7 [ssh key]
#
# It: installs Docker and adds swap if needed (first run), opens ports 80/443 in the
# VM's own firewall (Oracle's Ubuntu images block them by default; the cloud
# security list must allow them too), copies the committed tree of this repository
# (git archive HEAD), writes .env with the Groq key over ssh's stdin (never on a
# command line), and starts the API behind Caddy with HTTPS on <ip-with-dashes>.sslip.io.
#
# CODE_ONLY=1 layers new code onto the image already on the VM (fast; for code and config changes only).
# PREBUILT=1 builds the image on this machine and streams it to the VM instead of
# building there: use it for 1 GB VMs (Oracle's E2.1.Micro), where building the
# PyTorch layer would crawl through swap. The VM must have this machine's CPU
# architecture (x86_64 here).
#
# Settings (env, with defaults): CRED_GROQ_MODEL=openai/gpt-oss-120b,
# CRED_GROQ_AGENT_MODEL=openai/gpt-oss-20b, CRED_LLM_DEADLINE=25,
# CRED_DEMO_GLOBAL_PER_DAY=300, SITE_HOST=<ip>.sslip.io.
set -euo pipefail

target="${1:?usage: deploy.sh user@host [ssh-key]}"
key="${2:-$HOME/.ssh/oracle_cred}"
host="${target#*@}"
site="${SITE_HOST:-${host//./-}.sslip.io}"
model="${CRED_GROQ_MODEL:-openai/gpt-oss-120b}"
agent_model="${CRED_GROQ_AGENT_MODEL:-openai/gpt-oss-20b}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
ssh_=(ssh -i "$key" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 "$target")

if [[ -n "$(git -C "$repo" status --porcelain)" ]]; then
  echo "note: uncommitted changes are NOT deployed (the VM gets HEAD)" >&2
fi

echo "== preparing the VM"
"${ssh_[@]}" 'bash -s' <<'EOF'
set -euo pipefail
if ! sudo docker compose version >/dev/null 2>&1; then
  # Docker Engine + the compose plugin from Docker's own apt repository (works on
  # every Ubuntu release; older ones don't package compose v2)
  export DEBIAN_FRONTEND=noninteractive
  echo iptables-persistent iptables-persistent/autosave_v4 boolean true | sudo debconf-set-selections
  echo iptables-persistent iptables-persistent/autosave_v6 boolean true | sudo debconf-set-selections
  sudo apt-get update -qq
  sudo -E apt-get install -y -qq ca-certificates curl iptables-persistent >/dev/null
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -qq
  sudo -E apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-compose-plugin >/dev/null
  sudo usermod -aG docker "$USER"
fi
# small VMs (1 GB): add 2 GB of swap so the app fits; without it the VM freezes when
# memory runs out. fallocate is not supported on every filesystem, so fall back to dd,
# and stop if swap still isn't active.
if [ "$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)" -lt 3000 ] && [ -z "$(swapon --noheadings --show)" ]; then
  [ -f /swapfile ] || sudo fallocate -l 2G /swapfile 2>/dev/null || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null 2>&1 || true
  sudo swapon /swapfile 2>/dev/null || { sudo rm -f /swapfile; sudo dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none; sudo chmod 600 /swapfile; sudo mkswap /swapfile >/dev/null; sudo swapon /swapfile; }
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  sudo sysctl -q vm.swappiness=60
fi
[ "$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)" -ge 3000 ] || [ -n "$(swapon --noheadings --show)" ] || { echo "swap could not be enabled" >&2; exit 1; }
# Oracle's Ubuntu images REJECT everything but ssh in iptables: allow 80 and 443
for p in 80 443; do
  sudo iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 5 -p tcp --dport $p -j ACCEPT
done
sudo netfilter-persistent save >/dev/null 2>&1 || true
mkdir -p ~/cred-demo
sudo mkdir -p /srv/caddy-sites   # other demos on this VM put their Caddy sites here
EOF

echo "== copying the code (HEAD $(git -C "$repo" rev-parse --short HEAD))"
git -C "$repo" archive --format=tar HEAD | "${ssh_[@]}" 'rm -rf ~/cred-demo/src.new && mkdir -p ~/cred-demo/src.new && tar -x -C ~/cred-demo/src.new && rm -rf ~/cred-demo/src && mv ~/cred-demo/src.new ~/cred-demo/src'

echo "== writing settings"
{
  if [[ -n "${GROQ_KEY_FILE:-}" ]]; then
    printf 'GROQ_API_KEY=%s\n' "$(tr -d '[:space:]' < "$GROQ_KEY_FILE")"
    printf 'CRED_LLM_BACKEND=groq/%s\nCRED_LLM_AGENT_BACKEND=groq/%s\nCRED_LLM_FALLBACK=mock\nCRED_LLM_DEADLINE=%s\n' \
      "$model" "$agent_model" "${CRED_LLM_DEADLINE:-25}"
  else
    printf 'CRED_LLM_BACKEND=mock\n'
  fi
  printf 'CRED_DEMO_GLOBAL_PER_DAY=%s\nSITE_HOST=%s\n' "${CRED_DEMO_GLOBAL_PER_DAY:-300}" "$site"
} | "${ssh_[@]}" 'umask 077 && cat > ~/cred-demo/src/deploy/vm/.env'

if [[ "${CODE_ONLY:-}" == 1 ]]; then
  # The image on the VM already has every dependency and the embedding model: layer the new code on top of it there
  # (seconds, nothing large crosses the network). Use a full deploy when requirements change.
  echo "== layering the new code onto the image already on the VM"
  "${ssh_[@]}" 'cd ~/cred-demo/src && printf "FROM cred-support-agent:deploy\nCOPY . /app\nUSER 10001\n" > /tmp/Dockerfile.code \
    && sudo docker build -q -f /tmp/Dockerfile.code -t cred-support-agent:deploy . >/dev/null \
    && cd deploy/vm && sudo docker compose up -d --no-build --remove-orphans && sudo docker image prune -f >/dev/null'
elif [[ "${PREBUILT:-}" == 1 ]]; then
  echo "== building the image here and streaming it to the VM"
  remote_arch="$("${ssh_[@]}" uname -m)"
  [[ "$remote_arch" == "$(uname -m)" ]] || { echo "VM is $remote_arch, this machine is $(uname -m): build on the VM instead" >&2; exit 1; }
  git -C "$repo" archive --format=tar HEAD | DOCKER_BUILDKIT=0 docker build -q --memory 3g -t cred-support-agent:deploy - >/dev/null
  docker save cred-support-agent:deploy | gzip -1 | "${ssh_[@]}" 'gunzip | sudo docker load -q'
  echo "== starting"
  "${ssh_[@]}" 'cd ~/cred-demo/src/deploy/vm && sudo docker compose up -d --no-build --remove-orphans && sudo docker image prune -f >/dev/null'
else
  echo "== building and starting (the first build takes several minutes)"
  "${ssh_[@]}" 'cd ~/cred-demo/src/deploy/vm && sudo docker compose up -d --build --remove-orphans && sudo docker image prune -f >/dev/null'
fi

echo "== waiting for https://$site"
for _ in $(seq 1 60); do
  if curl -fsS -m 10 "https://$site/health" >/dev/null 2>&1; then
    echo "live: https://$site"
    exit 0
  fi
  sleep 10
done
echo "not answering yet; check on the VM: cd ~/cred-demo/src/deploy/vm && sudo docker compose logs" >&2
exit 1
