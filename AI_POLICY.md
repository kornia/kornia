# AI and contributions

AI tools are welcome in kornia development, and maintainers use them too.

Our policy is the social contract at the beginning of
[CONTRIBUTING.md](CONTRIBUTING.md#our-social-contract): tell us how AI helped and treat the resulting
work with care. We do not classify contributions by how much AI was involved, and
there is no separate set of rules for work made with AI.

The technical guidelines in `CONTRIBUTING.md` apply to all contributions, however they were made.

## Hard rules

These four rules come from the org-wide
[Kornia AI policy](https://github.com/kornia/.github/blob/main/AI_POLICY.md) and apply to every
contribution:

1. **Commit trailer.** Commits with AI-written content carry `Assisted-by: <agent>:<model>`, for
   example `Assisted-by: Claude Code:claude-opus-5-5`. A `Co-Authored-By: <AI> <noreply@...>`
   trailer that the tool adds is also accepted; you do not need both.
2. **No AI on `good first issue`.** Those issues exist so new contributors learn the codebase; do
   not solve them with AI tools.
3. **Bug reports need a human-reproduced minimal reproducer.** A human ran it on current `main`;
   include it and its actual output. Do not file unverified findings from an AI tool.
4. **Ask to be assigned before you work.**
   - Check the assignees, recent comments and linked pull requests first. Ask on the issue to be
     assigned, with a one-line plan, and wait. Work starts when a core maintainer assigns the
     issue to you; where scope agreement is required, the assignment comes with it. Asking first
     gives no right to the issue. A request with no answer after 14 days has lapsed; ask again if
     you still want it.
   - Only a human core maintainer assigns or unassigns issues. No agent does, not even a core
     maintainer's agent (org policy, section 3); it may mark a request with the
     `assignment:requested` label. In kornia-rs and kornia-slam a core maintainer's own pull
     request assigns its unassigned linked issues in that repository to them automatically.
   - An issue assigned only to core maintainers is reserved: it is not open for requests or
     outside pull requests. In kornia-rs and kornia-slam the workflow starts its description with
     `**Reserved for maintainer**`.
   - A pull request links its issue (`Closes #N`, at most five issues). `Part of #N` links count
     only when the pull request closes no issue. In kornia-rs and kornia-slam a pull request that
     links no issue, or an issue that a core maintainer did not assign to its author, is closed
     automatically. It reopens when a core maintainer assigns the issue, or when its description
     is edited after that. Do not open a second pull request instead. A core maintainer may also
     reopen it by hand.
   - The kornia-rs and kornia-slam check skips the core maintainers (the catch-all code owners)
     and the bot accounts listed in its workflow.
   - Open a draft pull request within 7 days of the assignment, or the assignment lapses: a core
     maintainer removes it and may assign someone else. A core maintainer's own assignment does
     not lapse.
   - One assignment per issue. Your agents count as you. Do not run several agents on one issue
     unless a maintainer asks for a comparison.
