# Prospective physical-friction transfer check, 2026-11-17

Declared while online policies are training; before any friction-shift
evaluation. Test all stage-2 final iteration-100 policies (`terminal`, `contact`,
`mae`, `random`), all three seeds, at friction 0.6 and 1.4. Training uses friction
1.0 only. No further policy/encoder training or checkpoint selection follows
these results within this cycle.

Change only the configured physics material static/dynamic friction. Retain
the object, goals, action scale, normal-force sensor and timestep. Use the
original validation grasp bank, settle for ten zero-command control steps
under the new friction, then save canonical measured snapshots and tactile
histories for paired restores across all policies. No privileged state enters
the actor. Record initial fraction with >=2 contacting finger groups; report
all grasps without filtering. Solver-cache limitations and a terminal/clean
repeat remain explicit. Success, drops, sustained hold and per-grasp differences
are measured in continuous episodes. These are 2,880 main evaluation episodes
plus reference repeats.

This extends evaluation from synthetic sensor shifts to a physical dynamics
shift. It remains prospective development evidence on reused grasps, not a
locked novel-object/task benchmark. Include both directions even if one is
negative. Preserve the candidate's JEPA/tactile-only constraints and compare
to equally trained non-JEPA research controls.
