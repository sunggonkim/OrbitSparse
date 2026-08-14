# OrbitSparse agent operating rules

## NERSC shared-filesystem safety (mandatory)

This repository is used on NERSC shared systems. Follow the official NERSC
[AI Coding Tools guidance](https://docs.nersc.gov/development/coding-agents/),
especially its Filesystem Safety section.

- Never recursively traverse `/`, `/global`, `/global/cfs`, `/global/homes`,
  `/pscratch`, `/opt`, `/usr`, or any other shared top-level directory. This
  applies on login and compute nodes.
- Do not use `find`, `bfs`, `fd`, `tree`, recursive `du`, recursive `grep`,
  recursive `ls`, globstar expansion, or recursive Python scans against those
  locations. Do not search system directories to locate executables.
- Before searching, identify a bounded project root. For this project, the
  allowed source root is the current repository directory. Constrain searches
  with `rg` to that root and use explicit filenames/depth/patterns whenever
  possible.
- Locate software only with `command -v`, `type -a`, `module spider`, package
  metadata, or a known environment prefix. Never replace a blocked broad scan
  with another traversal command.
- Do not disable or bypass filesystem-traversal hooks. A compute allocation is
  not permission for an unbounded shared-filesystem traversal.
- If the required path is not known and cannot be bounded safely, stop and ask
  the user instead of probing the filesystem.

## Command discipline for this repository

- Prefer `git status --short`, `rg -n PATTERN path`, `rg --files -g PATTERN .`,
  `git ls-files`, and explicit `stat`/`ls` on known paths.
- Never run a command rooted at `/etc`, `/opt`, `/usr`, `/global`, or `/pscratch`
  to discover files. Reading one explicitly known configuration file is allowed
  when required for the active task; broad enumeration is not.
- Keep generated evidence and temporary outputs under the repository's known
  directories or a job-specific path. Do not create one file per gate/sample
  on shared storage.
- Prefer bounded local/unit checks before requesting an allocation. Record
  command scope and classify infrastructure failures without retrying unsafe
  scans.
