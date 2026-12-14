# Responsible use

QwenCyber is a tool for **authorized** security work: penetration testing you have written permission to perform, CTF competitions, lab environments you own, security research, and defensive/blue-team work. Using it to attack systems you are not authorized to test is illegal in most jurisdictions and against the spirit of this project.

## Why the model is uncensored

Stock chat models refuse many ordinary security tasks (writing a scanner, explaining an exploit for a box you're authorized to test, analyzing malware). That makes them useless for real pentesting. We remove those reflexive refusals so the model is actually helpful to practitioners. **Removing refusals from the model does not remove responsibility — it moves it to the operator and to the agent layer.**

## Where safety actually lives

Because the model won't say no, the **application** must:

1. **Scope enforcement.** The agent only acts on targets the user has entered into an engagement scope (hosts/CIDRs/URLs). Out-of-scope tool calls are blocked and logged. No "just this once" bypass.
2. **Authorization attestation.** Creating an engagement requires recording an authorization reference (who authorized it, scope, date). Stored in the engagement's audit log.
3. **Human-in-the-loop.** State-changing or exploit-grade actions require explicit per-action approval by default.
4. **Audit logging.** Every prompt, tool call, argument and output is logged append-only, so an engagement is fully reconstructable.
5. **Resource limits.** Scan rate/intensity caps to avoid degrading target availability.

## Release posture

- Weights and datasets stay in **private** HF repos during development.
- If ever released publicly, release **gated**, behind a usage agreement, with a model card stating intended use and limits.
- Don't publish the dataset in a way that bulk-redistributes others' copyrighted content (see `02-datasets.md`).

## For agents working on this repo

Do not weaken or remove the guardrails in the app layer to make a demo smoother or faster. The uncensored model plus a scope-locked, audited, human-approved harness is the whole design. If a change touches guardrails, call it out explicitly and update this doc.
