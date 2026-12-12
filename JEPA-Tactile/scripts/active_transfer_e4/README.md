# E4 frozen E3-to-manipulation transfer

Launch from the repository root with `bash scripts/active_transfer_e4/launch.sh`. The one-GPU job uses the completed E3 block-16 inference export and qualified B2-native actor at update 20,250. E4 performs frozen evaluation. Its numerical tests and matched 32-episode pilot precede the 320-episode development bank and the independent 768-episode locked bank per condition.

E4-O uses oracle observations, E4-R substitutes the estimated goal-relative rotation, E4-F substitutes all object-state channels, and E4-H holds the initial commands before full substitution. The handoff is after 32 actions in a single native 600-action episode. The E3 reference, hidden state and original relative goal carry through it. See the generated observation mapping for the full 146-feature contract, quaternion gauge and raw-action approximation.

Completed batches are written atomically and skipped on restart. Per-episode JSON records and scalar traces cover the full banks. Matrix traces are retained for representative lanes. Pilot traces also preserve complete matched exploration histories. Source checkpoints remain separate from the experiment artifacts.
