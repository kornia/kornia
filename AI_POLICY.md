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
4. **Claim before you work.** Comment on the issue that you are taking it, then open a draft pull
   request that links it (`Closes #N`) within 7 days, after any required scope agreement.
   Otherwise the claim lapses and anyone may take the issue by saying so.
