# Project Instructions

> **System rules for all agents:** read `C:\dev\Nexus_Agent\instructions\SYSTEM.md` first (on OMAN: `~/dev/Nexus_Agent/instructions/SYSTEM.md`). Claude Code loads it automatically as `~/.claude/CLAUDE.md`; other tools must read it. This file holds only this project's own facts.


## General
- Always inspect the existing code before modifying it.
- Do not rewrite working code unnecessarily.
- Keep the existing architecture unless I explicitly ask to change it.
- Explain important changes briefly after completing them.

## Coding
- Use TypeScript.
- Prefer clean, modular code.
- Reuse existing components and utilities.
- Do not introduce new dependencies unless necessary.

## Testing
- Run the appropriate tests after making changes.
- Run the build when relevant.
- Fix errors you introduce before finishing.

## Terminal
- You may run normal development commands automatically.
- Do not delete files or directories unless I explicitly request it.
- Do not reset Git changes without asking me.
- NEVER change a repository's visibility / privacy (public ↔ private), transfer ownership, or change access/team/collaborator settings without my explicit permission. This includes GitHub settings — always ask first.

## Communication
- If something is unclear, inspect the project first.
- Before making a major architectural change, ask me.

## Releases
- When the user asks to **publish a release**, ship **GitHub tag + Windows installer (CI) + PyPI** (`dflash-console`). See `.cursor/rules/release.mdc` and `docs/RELEASING.md`.
- Use `.\scripts\publish-release.ps1` for the full flow; never skip PyPI unless the user explicitly requests GitHub-only.

<!-- backup-app:begin (managed by C:\dev\Backup-app; edit there) -->
## Backups (Backup-app)

- DEVELOPER's one backup system is **Backup-app** (`C:\dev\Backup-app`, http://127.0.0.1:8788). It already backs up this whole project every night (code, data, SQLite hot copies, git metadata; secrets such as `.env` only encrypted) to D:, E:, OMAN and Google Drive.
- Don't write backup scripts, scheduled tasks, zip copies or `backup` folders. To change what is backed up, or to back up before a risky change, use its API and tell Ilan what you changed.
- Status: `C:\dev\Backup-app\.venv\Scripts\python.exe -m backup_app api GET api/watch` (the token is handled for you; never print it).
- Back up now: `C:\dev\Backup-app\.venv\Scripts\python.exe -m backup_app api POST api/runs "{\"confirm_real\": true, \"source_ids\": [\"Dflash-Console\"], \"requested_by\": \"Dflash-Console agent\"}"`
- Guide (sources, rules, dry run, what not to do): `C:\dev\Backup-app\docs\FOR-AGENTS.md`.
- **"Push to backup-onevoice"** means: push to our own git server (works like GitHub, no size limits, http://production-server:3000/onevoice). Once per project: `C:\dev\Backup-app\.venv\Scripts\python.exe -m backup_app git setup C:\dev\Dflash-Console`; then plain `git push backup-onevoice <branch>` (`--all`, `--tags`), `git diff backup-onevoice/main`. Never force-push unless Ilan asks. Guide: `C:\dev\Backup-app\gitserver\README.md`.
<!-- backup-app:end -->
