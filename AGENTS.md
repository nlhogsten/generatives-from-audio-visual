# Agent rules

## Save finished work to GitHub

The owner asked on 4 December 2026 that every repository tell its agents to commit their
changes and merge them to GitHub without being asked. Work left on one computer can be lost
with that computer.

- When a change is done and its checks pass, commit it and merge it into `main` on GitHub
  in the same session. Do not ask first.
- Stage only the files your task changed. Never use `git add -A` in a folder that holds other
  work.
- Never commit secrets: `.env` files, keys, tokens or passwords.
- Push without force. Never rewrite history that is already on GitHub.
- If `main` refuses a direct push, push a branch, open a pull request and merge it.
- Unfinished work is pushed too, on its own branch, before the session ends.
- Before you end, check that `git status` is clean and that nothing is ahead of `origin`. If
  something could not be pushed, say what and why.
- This rule covers `main` and work branches. It does not cover release tags or a branch
  that deploys when it moves.
- This rule covers Git only. It gives no permission to deploy, publish, spend money or contact
  anyone.
