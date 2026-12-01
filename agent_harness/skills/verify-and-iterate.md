# Skill: Verify & Iterate Cleanly

## Development Loop
1. **Stay minimal**: check `git diff --stat bd049de3..HEAD` before committing. Do not create parallel wrappers, fake offline contract layers, or duplicate worktrees.
2. **Fast check first**: run `bash agent_harness/run.sh test` (CPU unit tests, < 30s) and verify imports before allocating GPU time.
3. **Real GPU verification**: run the smallest relevant real command via `agent_harness/run.sh` (`replay` / `eval-ws` / `mp-demo`) and inspect actual metrics + decodable MP4 video.
4. **Sync repos**: keep `/mnt/bn/navigation-hl/mlx/users/chenjunting/repo/2026/BEHAVIOR-1K` (`b1k2026-starter`) and `worktrees/b1k2026_dev` (`dev/b1k2026`) commit-synced.
5. **Maintain harness hygiene**:
   - Add a new row to `kb/pitfalls.md` only when a **new** root cause is proven on real hardware.
   - Keep `agent_harness/README.md` < 50 lines and each `kb/` or `skills/` file < 60 lines; split or prune instead of growing long docs.
