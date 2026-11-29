#!/usr/bin/env bash
# One-off Pi hardening (proposal, Step 0: "SSH keys only; firewall; automatic security updates").
# Run on the Pi by the owner:   cd ~/trading && sudo bash deploy/harden_pi.sh
#
# Written for this Pi as found on 2026-11-29: shared with pimon (8800), xrdp (3389),
# NFS client (rpcbind 111), mediamtx (when running), Tailscale; LAN 192.168.0.0/24 on wlan0.
# Keep your current SSH session open until you've checked a NEW one still logs in.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
LAN="${LAN:-192.168.0.0/24}"

echo "== 1. automatic security updates"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq unattended-upgrades ufw
cat > /etc/apt/apt.conf.d/20auto-upgrades <<'EOT'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
EOT
# Security updates only (Debian's default origins); no automatic reboots, so a trading run
# is never interrupted. Reboot by hand at a quiet time if a kernel update asks for it.
systemctl enable --now unattended-upgrades

echo "== 2. firewall (ufw): deny incoming by default"
ufw --force reset >/dev/null
ufw default deny incoming
ufw default allow outgoing
ufw allow in on tailscale0 comment 'Tailscale: SSH and everything from your own devices'
ufw allow 41641/udp comment 'Tailscale direct connections'
for port in 22 3389 8800; do
  ufw allow from "$LAN" to any port "$port" proto tcp comment 'home LAN'
done
for port in 8554 8888 8889 1935; do        # mediamtx defaults (RTSP, HLS, WebRTC, RTMP)
  ufw allow from "$LAN" to any port "$port" comment 'mediamtx, home LAN'
done
ufw allow from "$LAN" to any port 111 comment 'rpcbind/NFS, home LAN'
ufw allow from "$LAN" to any port 5353 proto udp comment 'mDNS, home LAN'
ufw --force enable
ufw status verbose

echo "== 3. SSH: keys only, no root login"
# Refuse to continue if this user has no authorised key (that would lock you out).
OWNER="${SUDO_USER:-michan}"
# (Found 2026-11-29: it was empty. Logins over Tailscale use Tailscale SSH, which doesn't
# use this file, so LAN SSH still relied on passwords.) Add a dedicated key first, from the laptop:
#   ssh-keygen -t ed25519 -f ~/.ssh/pi_trading -C pi-trading
#   type ~/.ssh/pi_trading.pub | ssh michan@100.119.249.68 "cat >> ~/.ssh/authorized_keys"
if ! [ -s "/home/$OWNER/.ssh/authorized_keys" ]; then
  echo "!! /home/$OWNER/.ssh/authorized_keys is empty: NOT disabling passwords (see the comment above)."
  echo "   Steps 1-2 are done; add a key and run this script again for step 3."; exit 1
fi
cat > /etc/ssh/sshd_config.d/10-keys-only.conf <<'EOT'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
PubkeyAuthentication yes
EOT
sshd -t                                    # config check; aborts (set -e) before reload if broken
systemctl reload ssh
sshd -T | grep -Ei '^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin|pubkeyauthentication)'

echo "== done. Now, from the laptop, open a NEW ssh session to check you still get in."
echo "   Undo the firewall: sudo ufw disable.  Undo SSH: sudo rm /etc/ssh/sshd_config.d/10-keys-only.conf && sudo systemctl reload ssh"
