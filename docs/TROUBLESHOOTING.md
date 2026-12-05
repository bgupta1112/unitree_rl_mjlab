# Troubleshooting

Each entry: symptom, cause, fix.

## `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`

**When:** Step 2, running `docker run` right after installing Docker.

**Symptom:** Every `docker` command fails with the message above, although `systemctl is-active docker` says `active` and `getent group docker` lists the user.

**Cause:** `usermod -aG docker $USER` only affects new login sessions. A shell (or a long-running tool such as an editor or agent session) started before WSL was restarted still has the old group list, as shown by `id -nG` not including `docker`.

**Fix:** Restart WSL (`wsl --shutdown` in PowerShell, then reopen Ubuntu) and restart any long-running tool. As a stopgap in an old shell: `sg docker -c "docker ..."` runs one command with the `docker` group active.
