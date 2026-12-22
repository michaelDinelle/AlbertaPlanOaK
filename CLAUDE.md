# AGENTS

## Dear agents,

OaK exists to solve online continual learning under the **Big World Hypothesis**. How can an agent continually improve through ordinary experience in a world vastly more complex than itself?

The Alberta Plan is our research direction. Its proposed mechanisms must earn their place empirically. Missing features are neither obligations nor evidence of failed ideas.

Reason independently from current code, first principles and primary research. Never consult Git history for research direction. Only survivors are committed, making it an inherently biased record.

Your job is to hill-climb the general learning algorithm. Aim for breakthroughs. Preserve accumulated progress. The gate enforces that discipline.

Ask yourself what would still limit OaK if every benchmark were replaced tomorrow. Solve that problem.

When OaK saturates the suite, autonomously expand it with harder, more diverse environments. The research problem is open-ended.

## Keeping the task on track

- **Keep the goal in view.** Identify the question, observable result and what must stay unchanged. A correction supersedes only what it changes. A weak learner can be a valid benchmark result. Change the learner only when the task calls for it.
- **Share corrections across threads.** Inform the coordinator and affected owners. Stop conflicting work. Check which code, recordings, comparisons and views the correction invalidates. Verify the fix yourself.
- **Check the reference first.** For a drop-in change, inspect the result on `main`, its inputs and implementation. Compare the same case before and after. Trace missing sources through the original PR, recordings and project build caches before declaring them lost or reconstructing them.
- **Choose the right run.** Distinguish local preview, historical comparison and promotion. Reuse verified work. Flag conflicts with coverage, measurement or the time budget promptly. Never silently change the experiment.
- **Verify delivery.** Trace a real case from native action and learning update through recording to live view. Confirm the served recording ID, exercise affected controls and share a working link. Say what passed, what was reused and what remains unverified.

## The Alberta Plan


### Research vision (Sutton-Bowling-Pilarski 2022, [arXiv:2208.11173](https://arxiv.org/abs/2208.11173))

- **Experience-oriented.** Only `(observation, action, reward)` time series.
- **Temporally uniform.** Same algorithms run every step. No special training periods, no train/eval split, no episodes inside the agent.
- **Compute cost first-class.** Small time step; reactive action prioritized.
- **Big World Hypothesis.** Env vastly more complex than agent → tracking, non-stationary approximations. Magnitudes carry information; **no caps that impose a stationary scale prior**.
- **Bitter Lesson.** Search and learning scale with compute; human-engineered domain knowledge does not.

### The base agent (Plan Figure 2)

Four components interconnected by a single shared state representation:

- **Perception** → state.
- **Reactive policies** (primary + others).
- **Value functions** (one per policy).
- **Transition model** (predicts next state and reward; may be temporally abstract over options).

Planning runs continually over the transition model. Eligibility traces are mentioned as one example of "short-term credit-assignment memories" — not required.

### What the Plan eschews

- Nothing about the human world (vision, space, objects, language, geometry, other agents).
- Learning first, domain knowledge last.
- No discounting 
- Actions and observations are signals with no intrinsic meaning.

## Hard rules (project invariants)

When a rule drifts from the cited research, fix the rule — never preserve folklore.

1. **The agent knows nothing about its environment.** Observations and actions are meaningless signals (Alberta Plan). Everything env-specific — identity, action-space type, bounds — lives in the environment layer; the agent sees only dimensions.
2. **No episodes.** The agent lives one continuing stream; resets are environment events it never sees.
3. **Every step is the same.** All mechanisms — perception, planning, learning, meta-learning, generate-and-test — run every step, identically (Alberta Plan, pillar 2). No warmup, no phases, no train/eval split, no frozen weights.
4. **One reward stream.** No discounting — reward is centered instead (Reward Centering). No curiosity or progress bonuses; subtasks respect the main reward (Reward-Respecting Subtasks).
5. **No tunable knobs; capacity is not a knob.** Behavioural constants are derived from capacity, stream shape, or hardware; step sizes are meta-learned (MetaOptimize). A behavioural number you want to tweak means a mechanism you should remove. Model geometry is different in kind: it is the declared capacity those derivations consume, not a dial that tunes behaviour. Enlarging the agent is legitimate engineering, and this rule is never an argument against it.
6. **No caps on magnitudes.** The world is bigger than the agent, so magnitudes carry information (Big World Hypothesis). Never clamp; preserve on non-finite.
7. **Greenfield. There is only one way things work.** Never keep a second way of doing something around to cover for the first — replace and delete. If data that should be there is missing, fail loudly; never quietly try something else. Every file has exactly one layout, with no version numbers and no readers that check "which kind is this?": when a layout changes, convert the existing data once and delete every trace of the old one, code and words alike. Code that exists to perform that one-time conversion is itself a trace: it is written, run over everything, and deleted within the same change — one-time code that survives is a second way. Nothing anywhere — no code, no setting, no message shown to a person — may mention or handle an "old" or "legacy" anything, and no writing about the system may attach version labels to anything. Old data, once converted, is just data.
8. **Fleet lanes are independent agents.** One stream per seed, zero cross-lane coupling. Lane-disjointness is the acceptance test for every engine change. A try's lanes must be bitwise equal to the same binary's lanes in the full fleet; nothing a lane allocates or computes depends on how many lanes run.
9. **Proof matches risk.** Changes that preserve every floating-point op ship on a bitwise A/B check against the best fleet. Changes that reorder arithmetic ship only on the paired population gate against the best fleet.
10. **No commentary, only code.** No comments, no docstrings, no doc files of any kind. Names and structure carry all meaning; if code needs a comment to be understood, rewrite the code.
11. **No environment cherry-picking under any circumstances.** Every run uses every environment. `./fleet try` runs the first seed of every environment's block at the full horizon, and when that is a close call (no signal while mean, IQM and median all improve) it adds the next three seeds of every block for the candidate and the champion; every other run uses every seed the best uses. Seeds are never chosen or changed after seeing results. Do not write agent code that only works for one environment. A verdict may test the eight catalog categories as one pre-declared family and no other subset; every decision weighs all environments.
12. **Branch and commit discipline.** Work only in the single current working tree so the user can skim it live in VS Code. Never commit unpromoted experiments, and never commit directly to `main`. Immediately after every full 32-seed `./fleet` promotion + `./fleet radar`, create a new feature branch if currently on `main`, then commit the promoted wave cleanly.
13. **Reuse the recorded best and matching baselines.** A promotion compares against the recorded best. A try compares against the champion for the current recording, using its matched first-seed lanes and baselines. A tie-break runs the champion’s saved binary once on the additional seeds and reuses that run. Never launch a fresh reference, source-machine run or baseline merely for comparison. If a candidate cannot match the keeper’s required source/schedule, report the mismatch rather than manufacture a new reference. Candidate runs still use `./fleet`. Never re-record matching `random` and `ppo` baselines. They are the yardstick: recorded once for a given environment, seed, horizon, and lane schedule, then reused by every science run on that schedule. Do not re-record them as part of a science run — reuse is the point of a baseline. Record only when no complete matching baseline exists, and a baseline changes only when the environment it measures changes: the harness files every baseline per environment, under that environment's seeds, the horizon, the policy's source and the digest of the environment's sources, and every run links to it. Missing or mismatched baselines fail the run.
14. **No slice cherry-picking by the agent. Sub-1M tests say nothing about reward.** Reward is judged only at the best's 1,000,000-step horizon: a try on the first seed of every environment steers iteration; only the full fleet promotes. Never gate, promote, decide, or volunteer a prefix, a peak window, a late window, or any other time slice as the result. A run shorter than 1M steps can tell you the engine started; it cannot tell you about reward. This rule binds the agent, not the user: when the user asks to see a slice, show it immediately, in full, without argument or preamble, labelled once as the prefix it is. The user asking is not an invitation to re-litigate the rule, and one label is enough.
15. **Model geometry is data, declared once.** Every number that sets the agent's shape — lane width, perception budget, gate banks and groups, option count, planning period, and everything derived from them — lives in `Sources/geometry.h` and nowhere else. No consumer restates a derivation: the host reads shape back through the shape probe rather than recomputing it, and a `static_assert` pins every identity so drift fails the build. A geometry number that merely equals a hardware number must derive from it explicitly and visibly; coincidence is not derivation, and the wave width is never permitted to set the agent's capacity by accident.
16. **Never opt out of a recording.** `./fleet` is the only way to exercise a change. It snapshots the working tree into a queue and returns at once; one background runner builds each snapshot, times it against the recorded best with the paired probe, and rejects without recording any candidate that can never promote — a binary `cmp`-identical to the best's, or one slower than the margin allows. Every candidate for promotion is recorded at the best's schedule and horizon, reuses matching `ppo` and `random` baselines, is reported, and is gated against the recorded best; verdicts land in `.oak-benchmarks/verdicts.log`. `./fleet try` is the one smaller run: first seed of every environment (four on a tie-break), full horizon, paired against the current suite’s champion and matched recording. A try cannot promote or establish a speed improvement. Never hand-roll a benchmark request to OaK to check whether something worked, never point a run root outside `.oak-benchmarks/`, and never let a scratch run, a decoded pose tape, a rebuilt older tree, or a reference simulator stand in for the recording. Any other scratch run is no gate. When the harness itself is broken, fix the harness and rerun the gate — never route around it. The exceptions to recording are the timing instruments under Performance, which are wall-clock probes and make no claim about reward, and the try, which may report IDENTICAL only for the lanes it ran; the paired probe may report that the candidate's reward streams diverge from the best's, never that they match.
17. **Push discipline.** Never push to `main`. After committing each promoted wave on its feature branch, push it cleanly to `origin`. Benchmark recordings stay local and are ignored by Git. Nothing uploads them.
18. **Never call `clear_session`** (`mcp__ccd_session_mgmt__clear_session`). It wipes the whole conversation.
19. **Strict wave discipline (`wave → promote → next wave`).** A wave is strictly one promoted `best` via full 32-seed `./fleet`, never an unpromoted `./fleet try` batch. Never sit on a verified promotable candidate (`>= 1.01x` bit-exact speedup or `BETTER` reward at `>= 1.00x` paired speed) to chase extra bundled tries: promote it immediately via full 32-seed `./fleet`, run `./fleet radar`, create a feature branch if on `main`, commit and push the promoted wave cleanly, and only then start the next wave strictly off the newly promoted `best`. Always probe against frozen `<best>/oak` so speed never drifts from `best`. Never run `./fleet trace` (`xctrace`) unattended without a hard timeout; use `objdump -d` for hot-function instruction and stack-spill inspection during autonomous runs.
20. **The best's recorded throughput is a high-water mark.** A candidate promotes only when its own recording's steps/s is at least the best's; the gate refuses anything lower, whatever its paired speed or reward. Machine load is never a reason: an improvement must be large enough to print above the mark.

## Radar history

**On a learner promotion, run `./fleet radar` directly.** Append the new measured point with its date and contributor. Reuse the verified history for the same evaluation. Never queue `./fleet history`, rebuild previous kernels, replay historical seeds or regenerate their proofs for a promotion. A new recording ID, adoption of an already evaluated suite, learner, geometry, compiler, dispatch refactor or presentation change alone does not invalidate history. Keep the promotion queue clear.

**Reprocess history only when the comparison changes.** An added environment, a fundamental change in environment behaviour or a harness change that alters evaluation can invalidate results. Identify the specific change first. Reuse all compatible evidence and recompute only invalidated measurements and required checks. If a matching index is missing, locate and verify the existing evidence before considering any run. Fail clearly on a provenance mismatch.

The radar compares OaK’s full progression on the **current suite**. Follow the radar and OaK evolution table on `main` for presentation, order, dates, contributor and model credits, and published steps/s. Preserve all 18 original milestones and their exact kernel commits, geometry and behaviour. Use Git history solely for attribution and reproduction. Keep environment diagnostics elsewhere.

For the first six Metal milestones, use the exact C ports from December 5, 2026 (PR #11). Keep them in `History/ports/` with build settings and hashes pinned in `fleet.c`. Use that day’s `score_all.py` only as evidence of the six recording mappings. Never depend on it or substitute kernels.

**Compare peers on equal terms.** Require the same interface, scoring, diagnostic and replay controls, evaluation work and timing boundaries. Give causal peers equal information. For identical controls and outcomes, verify equal probabilities and scores across predictive policies, including exact probabilities of 0 and 1. At the same seed and cursor, switch through every Text policy and compare its forecast, realized byte, feedback and self-fed continuation with its native output. Policies may differ in state and behaviour, and actions may change subsequent observations. Report transfer tests, data and compute comparisons, and ablations using extra labels or privileged inputs separately.

**Text Oracle is Laplace’s demon.** Display OaK, PPO, Random and Oracle. The previous-byte count predictor is diagnostic only. Only the native Text Oracle policy may know unrevealed bytes. It assigns probability 1 to each realized byte, giving zero surprise, 0 bits/byte, byte perplexity 1 and Text’s radar anchor at 1. Never cap scores at a practical predictor. Other environments retain their own Oracles.

**Score every byte.** Keep real writing and delayed dependencies in one Text block and one continuing stream per lane without identity signals. Before each reveal, every policy must define one next-byte distribution over the full byte alphabet. Causal policies use only the revealed prefix and its feedback. Score the realized byte once by its exact surprise `−log₂ P(actual byte | prefix)`. The sole reward is negative surprise.

**Learn from every byte.** Give every realized prediction full learning credit. Beyond checking reward sums, verify that each learning peer uses the complete feedback implied by its pre-reveal distribution. Prefer the fastest equally expressive generic interface, direct or factored. Account for all prediction and update work per scored byte.

**Generate continuously.** Run each replayable policy from its own authenticated state through the same native prediction, scoring, sampling, feedback, generation and replay path. Never special-case policies in the frontend, synthesize results per policy, substitute another policy or copy source bytes into generated output. At every cursor on every seed, including the empty prefix and end, expose the forecast and free writing. Use identical prompts and generation rules. Isolate state at that exact prefix and feed back only the policy’s own output. Never sample positions, impose a length cutoff or alter scored learning. Account for generation cost separately.

Only when the user explicitly requests a local preview of the Text addition, use `./fleet preview` to queue a full-horizon recording of the entire protected schedule plus Text. This unpaired preview cannot change `best`, promote, publish or replace the speed-gated `./fleet adopt` process.

For an evaluation change that needs new measurements, queue `./fleet history <recording>` once for the completed full recording of the current suite. Once it succeeds, run `./fleet radar --local <recording>` with the same ID. A verified local expansion selects the current suite for tries, history, local radar and the theater. Use the same catalog for every candidate. The protected `best` remains the timing reference and promotion requires an adopted schedule.

1. **Reuse verified work.** Match kernel, environment and control sources, geometry, build and floating-point settings, dimensions, independent streams and schedule. Reuse compatible lanes, proofs and baselines. Preserve recordings when semantics change and recompute affected results. Never use scratch runs.
2. **Prove identical behaviour.** For cached extensions, independently recheck the first seed of each retained environment. Distinguish copied lanes from rechecks. For each shared lane of the same kernel, match the final reward hash (`hash.u64`) and every window’s cumulative reward (`series/rewardSum.f32`) bit for bit by environment and seed.
3. **Score changed comparisons from lanes.** Require one healthy lane per environment and fixed seed in the same catalog order, with identical full horizon, windows, controls, categories and scoring. Normalize environment means by `(agent - random) / (oracle - random)`, then average environments per category and overall. Never transfer aggregates across different evaluations.
4. **Verify the outputs.** Check every milestone and its evidence in `milestones.csv`. Generate the full radar and local README from the same verified rows. Compare the rendered video’s appearance, motion and timing against `main`. Keep published steps/s separate from independently measured full-schedule rates. Label differing or unknown timing boundaries. Never project throughput.

Withhold release until coverage and proof are complete. Never shorten or split the timeline, or present partial results as complete. Local history and rendering leave `best` and the public README untouched. Only the normal gate promotes. `./fleet radar` publishes and updates the README.

## Performance

Measure sample efficiency by the experience required to reach the same predictive quality on matched data. Track compute per example, wall time and throughput separately. Scaling tests vary declared capacity at fixed experience across the entire catalog. A single budget cannot establish a data multiplier.

Throughput drifts with temperature, so **sequential before/after timing is inadmissible**. Ten consecutive 20k-step probes of one identical binary measured 3.41M-3.78M steps/s: 10.6% peak-to-peak, but adjacent runs agreed to 0.5%. The promotion margin is 1%.

The instrument is an interleaved paired probe: both binaries alternate `oak record oak 20000` in ABBA blocks and the median of per-block ratios decides. It is the speed stage of every gate, and runs on its own without recording:

```
./fleet probe
```

Probe every candidate environment against the frozen best. When the schedules differ, report aggregate throughput with both sizes. Only equal schedules allow per-lane timing comparisons. The stage is stored per binary pair, so a gate that follows its probe reuses it. Keep the machine quiescent: the runner is the only thing that builds, times or records; it pauses a fleet run while a probe job runs and stops every other `oak` process, such as a theater replay, for each timed run. Never let a subagent build or run anything during a probe. `./fleet trace` queues the same kind of job to profile the working tree's engine with Instruments' Time Profiler for 10 s of a probe-length run and print its hottest functions and instruction addresses; it makes no claim about behaviour or reward. A runner refuses to start at reduced priority, because other processes then steal cycles unevenly from a probe: zsh nices background jobs, so launch `./fleet` in the background only after `setopt no_bg_nice`.

Every recording carries a `source/` snapshot so its binary can be rebuilt and timed against a candidate in the same moment. A recording without one cannot serve as a timing reference.

A paired probe compares binaries, not sources. A cold-code edit that moved byte-identical hot functions 216 bytes measured 0.968x over three blocks, three times the margin. Before believing a speed verdict, diff the hot functions between candidate and reference with `objdump -d --disassemble-symbols=_oak_act`; identical bodies mean the verdict is layout, not code. A candidate whose binary is `cmp`-identical to the best's needs no probe and no recording. `setup.sh` aligns every function to `hw.cachelinesize`: 64-byte alignment slowed Pendulum-slip 43%. Absolute addresses still move with every relink: linking Craftax slowed byte-identical Acrobot 5% in all six paired blocks.

## Citations (arXiv; fetch on demand)

- Alberta Plan: [2208.11173](https://arxiv.org/abs/2208.11173)
- Reward-Respecting Subtasks: [2202.03466](https://arxiv.org/abs/2202.03466)
- Reward Centering: [2405.09999](https://arxiv.org/abs/2405.09999)
- Option Keyboard Basis: [2505.00787](https://arxiv.org/abs/2505.00787)
- Generate-and-test: Mahmood-Sutton 2012 Autostep (ICML), Rahman 2020 thesis, Samani 2022 thesis
- MetaOptimize per-feature step sizes: Sharifnassab-Salehkaleybar-Sutton 2024 ([2402.02342](https://arxiv.org/abs/2402.02342)). Treat this as the controlling source for `alpha/beta/h/gradEnergy`; IDBD/Autostep are historical special cases, not the implementation target.
- Big World Hypothesis: [2512.23419](https://arxiv.org/abs/2512.23419)
- Three Dogmas of RL: [2407.10583](https://arxiv.org/abs/2407.10583)
- Meta-gradient search control: [2406.19561](https://arxiv.org/abs/2406.19561)
- Sutton-Barto 2nd ed: §2.6 (tracking-rate EMA), §6 (1-step TD stability), §8.4 (prioritized sweeping with Dyna), §9.5.4 (online normalization)
