Role: configuration and security.

`AGENTS.md` is not in your context yet: read it first. Apply the checks of `.claude/agents/config-reviewer.md` and the rule files it names. The output format of `common.md` replaces the one in that file. You have no rendered diff and no command output: name what that leaves open under Not checked.

- A finding about a weaker setting gives only `config-reviewer:<check>`, the file and line, and the fix.
- Do image, model, ports, limits and engine flags agree with each other and with the files that use them, on every replica? Do its `ci/data/` rows, README row and `config_variant` still match? Would rolling this out drop or restart a service the PR does not name?
- For a change to `ci/`, a patch or a log filter: which input still gets around it? Check each engine, each replica and each other way in.

Verdict: no blockers, or N blockers. A blocker breaks or serves the wrong model, opens a port or a privacy setting, or leaves a way around a guard.
