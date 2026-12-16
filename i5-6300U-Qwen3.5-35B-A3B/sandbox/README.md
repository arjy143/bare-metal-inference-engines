# Running IK and an agent in a sandbox

The model can't do anything by itself: `ik serve` only turns text into text.
It can act on the computer only through the program that carries out its
`tool_calls` (the agent harness). So the sandbox has two goals:

1. The **agent**, which runs the commands the model writes, gets a disposable
   Linux userland. It can write only to `./work`, and it can reach the internet
   only through a proxy that allows a short list of domains.
2. The **engine** (`ik serve`) gets no network route at all and a read-only
   model. It parses whatever the agent sends it, so a bug in its HTTP/JSON code
   should lead nowhere.

```
                 internal network "sandbox" (no route out)
  ┌────────────────────────────────────────────────────────────┐
  │  agent ──HTTP──▶ engine (ik serve, static binary, scratch) │
  │    │  rw: ./work only                ro: models/*.ikm      │
  │    └──HTTP(S) proxy──▶ proxy (squid) ─────────────────────────▶ internet
  └────────────────────────────────────────────────────────────┘   allowlisted
                                                                    domains only
```

## Setup (once)

Docker isn't installed on this machine yet. Debian 13 packages are recent enough
(the DNS leak CVE-2024-29018 is fixed in Docker ≥ 25.0.5; the compose file also
works around it):

```sh
sudo apt install docker.io docker-compose docker-buildx
sudo usermod -aG docker $USER     # then log out and back in
```

Being in the `docker` group is equivalent to having root on the host. That is
fine for you, but keep it in mind. [Rootless Docker](https://docs.docker.com/engine/security/rootless/)
avoids it, and this setup works with it too.

## Use

```sh
cd sandbox
docker compose up -d --build      # build and start engine + proxy (model load ~20 s)
./verify.sh                       # ~20 checks that the isolation actually holds
docker compose run --rm agent     # interactive agent; Ctrl-D to leave
docker compose run --rm agent "summarise the files in /work"   # one-shot task
docker compose run --rm agent --confirm                        # approve each command
docker compose logs -f proxy      # see every request the agent made, allowed or not
docker compose down               # stop everything
```

- **Let the agent reach a site:** add it to `proxy/allowed_domains.txt`, then run
  `docker compose restart proxy`.
- **Give the agent more tools** (pip packages, compilers, …): add them to
  `agent/Dockerfile` and rebuild. The container's filesystem is read-only at run
  time.
- **Use a different model file:** `IK_MODEL=/path/to/x.ikm docker compose up -d`.
- **Use the engine from the host** (your editor, `curl`): run
  `docker compose --profile host-access up -d` and point the client at
  `http://127.0.0.1:8080/v1`. Only host loopback is exposed.
- **Use a different agent harness:** replace `agent/` with your harness's image
  and keep the `agent:` service settings. Any OpenAI-compatible harness works.
  It picks up `OPENAI_BASE_URL=http://engine:8080/v1` and the proxy variables
  from the environment.

## What each layer does

| layer | engine | agent | proxy |
|---|---|---|---|
| network | internal only, no egress | internal only; egress only via proxy | internal + outside |
| DNS for outside names | n/a | blocked (`dns: 192.0.2.1`) | yes |
| filesystem | read-only; model bind-mounted `:ro` | read-only; `./work` rw, `/tmp` tmpfs (noexec) | read-only; tmpfs |
| user | uid 1000 | uid 1000 | `proxy` |
| capabilities / setuid | none / `no-new-privileges` | none / `no-new-privileges` | none / `no-new-privileges` |
| image contents | just the static `ik` binary | Debian slim + bash, curl, git, python3 | ubuntu/squid |
| limits | pids 64 (no memory cap, see compose.yaml) | 1 CPU, 2 GB, 256 pids | 256 MB, 128 pids |

The proxy also refuses requests to loopback, private/LAN, link-local
(cloud metadata) and Docker addresses. That covers allowed names that resolve
to such addresses, so the agent can't reach your router, other machines on
your network, or services on the host. It allows only ports 80 and 443.

## What it does not protect against

- **Data you put in `./work`.** The agent can read all of it and send it to
  any allowed domain. Every allowlisted site is a possible way out.
- **Files the agent writes into `./work`.** Treat scripts, notebooks,
  `Makefile`s and `.git/hooks` in there as untrusted before you run or open
  them on the host. This is the easiest route out of the sandbox.
- **Kernel or Docker escapes.** Containers share the host kernel, so keep
  Docker and the kernel updated. For a stronger boundary, use gVisor
  (`runtime: runsc` on the agent) or a VM.
- **Bad answers.** The sandbox limits what the model can do to the machine,
  not whether what it says is correct.

## Performance

The engine runs at the same speed in the container: no virtualisation, the
model's page cache is shared with the host, and `-march=native` is applied at
image build time. The agent is capped at one CPU so it can't take threads
away from decoding.
