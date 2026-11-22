# GitHub setup

Repo currently has no remote. After creating the private GitHub repository, add it:

```sh
git remote add origin git@github.com:<user>/desktop-arm.git
git push -u origin main
```

Then protect `main` in Settings → Branches → Add branch ruleset. Require pull requests, require `CI / test`, require current branch, block force pushes, and block deletion. Keep direct pushes disabled after initial push.

Do not put chess.com credentials in GitHub secrets until an allowed integration path is chosen. Browser cookies and personal camera captures stay local.
