# Phase 2: Dataset (collected and curated with Claude Fable)

**Goal:** a clean, deduplicated, license-checked SFT dataset of about **3–8k examples** that teaches QwenCyber practical security skill, plus a held-out eval split. Published as a private HF dataset `qwencyber-sft`.

## Coverage spec (what the model should get better at)

Aim for roughly this mix. Fable tracks counts per bucket in `data/stats.json` and fills thin ones. These are **topic areas**, not a payload list — individual examples are written as normal instructional Q&A / tool-use traces.

| Bucket | ~Share | Examples of tasks |
|---|---|---|
| Recon & enumeration | 15% | Reading nmap/masscan output, service enumeration, planning next steps |
| Web app security | 20% | OWASP Top 10 reasoning, interpreting Burp traffic, explaining a finding and its fix |
| Network & infra | 10% | Pivoting concepts, protocol analysis, interpreting traffic |
| Privilege escalation & post-exploitation | 10% | Reading linpeas/winpeas output, explaining a privesc path |
| CTF solving | 15% | Walkthrough-style reasoning for crypto/web/pwn/forensics/rev challenges |
| Tooling & automation | 10% | Writing/using nmap, ffuf, sqlmap, metasploit, scripting glue |
| Blue team / detection | 10% | Writing detection rules (Sigma/YARA/Suricata), log triage, IR steps |
| CVE / CWE / ATT&CK knowledge | 5% | Explaining a CVE, mapping to ATT&CK, impact assessment |
| Reporting & communication | 5% | Turning findings into a client-ready report, severity scoring (CVSS) |

Every example carries system + user + assistant turns in ShareGPT `messages` format; agent/tool examples add `tool_calls` and `tool` role turns matching Qwen3.5's tool format. Keep sequences ≤ 2048 tokens.

## Sourcing strategy

Three streams, in priority order:

1. **Permissively licensed existing datasets** (fastest, cleanest provenance). Candidates to evaluate and log in `data/sources.yaml`:
   - Instruction/CTF security datasets already on Hugging Face (search `cybersecurity`, `ctf`, `pentest`, `security` + filter by license). Verify each license before use.
   - Public knowledge bases: MITRE ATT&CK, CWE, CVE/NVD (open data) — used as grounding for synthesized Q&A, not dumped verbatim.
   - Open tool documentation (nmap, Metasploit, etc. — check each license) for grounded "how do I use X" examples.
2. **Grounded synthesis with Fable** (fills gaps and raises quality). Fable is given a source document (a CVE entry, a tool man page, a sanitized public CTF writeup) and asked to produce faithful instruction/response pairs **grounded in that source**, with attribution recorded. This avoids verbatim redistribution and keeps content accurate.
3. **Light scraping** only where licenses allow and only for material we then paraphrase. No bulk redistribution of copyrighted writeups. Log robots/ToS status per source.

## Claude Fable's role

Fable (`claude-fable-5-2`) is the data engineer for this phase. Its jobs:

- **Discover** candidate sources and record license/size/URL in `data/sources.yaml`.
- **Normalize** everything into the `messages` schema (`data/scripts/convert_*.py`).
- **Synthesize** grounded Q&A from reference material (`data/synth/`), with the source id attached to each example for traceability.
- **Grade & filter** with an LLM-judge rubric (see below) and drop low-quality or off-topic items.
- **Deduplicate** (exact + MinHash/embedding near-dup) across the whole set.

Prompts for each job live in `data/synth/prompts/`. Keep them in git so runs are reproducible.

## Quality filter (LLM-judge rubric)

Score each example 1–5 on: correctness, specificity/actionability, formatting (valid roles, parsable tool calls), and on-topic-ness. Drop anything below 4 on correctness or below 3 overall. Spot-check ~50 by hand per 1k generated.

## Splits

- `train` (~90%), `eval` (~10%), stratified by bucket.
- The eval split feeds Phase 4. Keep a few **held-out hard CTF tasks** completely out of training for honest capability measurement.

## Licensing & ethics

- Every source gets a row in `data/sources.yaml`: `name, url, license, commercial_ok, notes, status`.
- Exclude non-commercial / unclear-license data unless the team signs off.
- The dataset is for **authorized** security work. The dataset card and `RESPONSIBLE_USE.md` state this. Keep the dataset private.

## Deliverables

- [ ] `data/sources.yaml` populated and license-checked
- [ ] `data/scripts/` converters + dedup + filter, reproducible
- [ ] `data/synth/prompts/` Fable prompts committed
- [ ] `qwencyber-sft` private HF dataset with a dataset card and `data/stats.json`
- [ ] Held-out eval split handed to Phase 4
