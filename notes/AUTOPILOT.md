# Autopilot journal (newest first)

Unattended sessions on UCloud (`autopilot/supervisor.sh`, handoff `autopilot/MISSION.md`). Each entry: what the
session saw, what it decided, reasons, assumptions, alternatives, what it started. The final session writes a
summary for the user at the top.

## Final summary for the user (s49, 2026-11-28 23:10; written early, all declared work done, `ap stop` after it)

Everything is exploratory. Test = 111 LiTS / 238 MSD07, per-case tumour Dice, baseline = mean of the two `all` runs
(liver 0.303, pancreas 0.177), 95 % paired bootstrap CI. Test was never used to choose; every test comparison was
declared in this journal before its result. Logs: `$PROJ/logs/<job>_<date>.log` (each entry below names its log).

**1. Working thesis (pre vs post): holds on both organs, on 2-run means.**
- Liver one-organ rule: ccRepair (labels) vs baseline+ccPost (predictions) −0.006 [−0.017, +0.003], equivalent
  within ±0.02 (s11). Position rule: posRepair (2 runs) vs baseline+pos −0.010 [−0.023, +0.002] (s23; lower bound
  just misses ±0.02).
- Pancreas minLes: minLesRepair (2 runs) vs baseline+minLes +0.005 [−0.008, +0.017], equivalent (s25).
- Single pre-arm runs mislead both ways (posRepair runs 0.291 / 0.320, minLesRepair 0.169 / 0.206): repaired-label
  arms vary 0.03-0.04 between runs, baselines only 0.004 (liver, 3 runs) / 0.018 (pancreas, 3 runs) (s26, s30).
**2. Anatomical vs control rules on the predictions.**
- Liver (s9): tumTouch +0.063 [+0.046, +0.081] and pos +0.013 confirmed, tissueVal +0.009 not; nothing adds to ccPost
  (+0.078). A matched random piece removal hurts (−0.19), so the gain is anatomy (disconnected FP pieces). But a generic
  opening (open1 +0.011) equals pos on tumour Dice.
- Liver probability rules (L2, s32, val): none adds to ccPost → nothing frozen, no test.
- Pancreas: ccPost hurts (−0.02 / −0.03, s2: fragmented gland). Confirmed (s14): grow0.1+minLes / +tumNear10 /
  +pos+minLes +0.020 / +0.020 / +0.021, gland Dice +0.05; but the plain threshold 0.1 gives the same gain, so the
  anatomy adds nothing: it is a calibration fix plus small-piece removal. pos+minLes not confirmed (+0.007).
- Label counts (s10, s15): liver tumTouch changes 598 labels (its pre twin = ccRepair), pos 84; pancreas minLes 131,
  pos 5 (the generator already obeys it).
**3. Image gap, not filters, limits pancreas.** thickSlice −0.016 [−0.030, −0.002] (s12; gland +0.03 on thick-slice
  scans only). Liver contrast phase (L1c, s47): real test all contrast-enhanced (0 non-contrast / 3 arterial / 45 PV /
  63 late), MAISI pool mostly non-contrast (612 / 45 / 2 / 340) → a likely second appearance gap (descriptive).
**4. Liver extension.**
- L1 (s29): the misses are small lesions (recall 0.1-1 ml ~0.2, 1-10 ml ~0.65, ≥ 10 ml ~0.95). ccPost's gain is FP
  removal in small/medium-burden cases. 3-run vote +0.009 [+0.006, +0.012] → below the +0.01 bar, not met.
- L3 tumour-size arms (subsets of the 999 ccAucRepair labels, ~590 volumes each, 2 runs each; `reports/data/test_eval_liver/size/`):
  sizeLarge 0.421 (runs 0.419 / 0.423), sizeRand 0.410 (0.426 / 0.395), sizeSmall 0.112 (0.106 / 0.117).
  **Declared primary Large − Rand +0.011 [−0.010, +0.031] (ccPost +0.015 [−0.006, +0.036]) → not met**: no evidence
  that large tumours help beyond a random subset. sizeSmall −0.191 vs baseline: it covers almost none of the large
  lesions (10-100 ml coverage 0.01 vs 0.70).
  Hint, not declared: both 590-volume subsets beat the full 999 ccAucRepair (Large +0.029 [+0.013, +0.046], Rand
  +0.018 [+0.003, +0.035]). Caveats: Rand's runs differ 0.031, and the subsets hold 30 % tumour-free volumes against
  18 % in the full set. This is the user's follow-up E1-E4 (BACKLOG).
  sizeLarge has far fewer FP pieces (2.6 / case vs 8.9 for Rand, 10.8 for ccAucRepair) at the same lesion recall.

**What failed / caveats:**
- s28: the L1 run list was wrong. 101:2 is ccReject, not all_rep3. Fixed, re-run, criterion unchanged.
- s32: L2 test probabilities killed at 55/111 (fold 0). Partial files are left in D101 f0 (`--continue_prediction` can finish them).
- lits_091 empty/empty → nan convention (s44), so one size row shows nan.
- Pancreas run noise (0.018) makes the 0.01 floor tight there.

**Decisions to check:**
- L2 froze an empty set, judging against ccPost as the reference.
- s26: a 3rd pancreas baseline was run instead of stopping early.
- s45-s47: L1c was run on the CPU.
- s48: no further arm, because a 7-h arm would have ended after the deadline.

**Recommended next steps:**
- Review and merge branch `autopilot`.
- Put the pre ≈ post result (2-run means, both organs) and the anatomy vs random/opening controls in the paper story.
- Decide E1-E4 ("fewer volumes beat 999": control the tumour-free share, ≥ 3 runs).
- Contrast-phase gap: MAISI cannot be told the phase. Options: HU/contrast augmentation, or report it as a limitation.
- Pancreas: an appearance problem (fat, lobulation), not a filter problem.
- Rebuild report 4 / the deck with the L3 + autopilot numbers.

**State at stop:** no jobs running (gpu and cpu idle since 22:55). **The UCloud job can be stopped now.**

### s49 2026-11-28 23:10, event job_finished (L3_final_eval)
Saw: cpu `L3_final_eval` exit 0 after 0.19 h (`$PROJ/logs/L3_final_eval_20261128_224429.log`; the 1 "error" line is
table text). size/summary.md now with both sizeSmall runs: sizeSmall (0.112) vs baseline −0.191 [−0.260, −0.125],
vs sizeRand −0.299, vs ccAucRepair −0.281; primary Large − Rand unchanged +0.011 [−0.010, +0.031] (not met).
phase/summary.md: sizeSmall per phase arterial 0.015 / PV 0.077 / late 0.141.
Decision: no new jobs on either lane; final summary written early (above); `ap stop`.
Reasons: MISSION "if everything worth doing is done before the deadline, write the final summary early and ap stop";
no declared work left, and no GPU arm fits before 05:20 (s48).
Assumptions: none new.
Alternatives considered: a follow-up E1 subset run (does not fit in 6.4 h with test; not declared; user's choice).
Started: nothing.

### s48 2026-11-28 22:50, event job_finished (L3_sizeSmall_rep2)
Saw: gpu `L3_sizeSmall_rep2` exit 0 after 7.06 h (`$PROJ/logs/L3_sizeSmall_rep2_20261128_153926.log`; the 3 "error"
lines are table text). D104 f7, 1000 epochs, real val Dice liver 0.847 / tumour 0.117, 111/111 test predictions.
**Test 111 tumour Dice 0.117 vs baseline 0.303: −0.186 [−0.255, −0.120] p 6e-6** (sizeSmall f4 0.106: runs differ
0.011); liver 0.878; lesion recall 0.298 (>= 1 ml 0.500); FP pieces/case 11.3, FP ml/case 1.2; thesis 40 −0.173
[−0.286, −0.058]. Confirms s39: training on small synthetic tumours only misses real lesions of every size.
Decision: gpu: nothing (no further arm fits: a 7-h arm would end ~05:50, past the 05:20 deadline; no declared
candidate). cpu **`L3_final_eval`**: `size_eval.py --workers 12` (all size arms on 2 runs), then `phase_eval.py`
(phase table with sizeSmall_rep2). Next session (its end, ~10 min): numbers into notes, final summary early, `ap stop`.
Reasons: MISSION L3 / L1c / "if everything is done, write the final summary early and ap stop".
Assumptions: size_eval takes ~5 min as in s43/s44; phase_eval seconds.
Alternatives considered: running both inside this session (they are work jobs; rules say detached + logged).
Started: cpu `L3_final_eval` (log in the NOTES Log).

### s47 2026-11-28 20:20, event job_finished (L1c_phase)
Saw: cpu `L1c_phase` exit 0 after 1.15 h (`$PROJ/logs/L1c_phase_20261128_190619.log`, 0 error lines; only torch
FutureWarnings): 111/111 cases segmented, `reports/data/test_eval_liver/phase/` (phase.csv, summary.md). Real test
aorta median 143 HU (p5 106, p95 206), portal vein 156. **Phase mix test 0 non-contrast / 3 arterial / 45 portal
venous / 63 late vs MAISI pool 612 / 45 / 2 / 340** (`reports/data/liver_check/summary.md` §5, same rule): the
synthetic pool is mostly non-contrast, the real test fully contrast-enhanced → a contrast-phase gap; descriptive,
nothing chosen from it (a candidate explanation for the residual liver gap; follow-up for the user, not run).
Tumour Dice per phase in summary.md (burden differs between phases, so not a phase effect).
gpu `L3_sizeSmall_rep2` healthy (epoch ~920/1000, status ETA training 20:37, test → ~21:20).
Decision: cpu: nothing now; `phase_eval.py` is re-run after the final size eval (needs Small_rep2's test
predictions). gpu: keep training. Next session (Small_rep2 end): cpu `size_eval.py`, then `phase_eval.py`, then the
final summary early and `ap stop`.
Reasons: MISSION L3/L1c; no other declared work waits on the cpu lane.
Assumptions: the gpu job end wakes the next session (~21:20).
Alternatives considered: re-running phase_eval now (pointless: size/cases.csv lacks Small_rep2 until the size eval).
Started: nothing.

### s46 2026-11-28 19:06, event job_finished (L1c_ts_install)
Saw: cpu `L1c_ts_install` exit 0 after 0.06 h (`$PROJ/logs/L1c_ts_install_20261128_190107.log`): TotalSegmentator
2.18.0 in `$PROJ/venv-ts` (freeze `$PROJ/venv-ts-freeze.txt`), `total` weights 1.4 GB in `$PROJ/totalseg_weights`;
pip + weight download only → L1c allowed (MISSION). Timing test `L1c_ts_timing` (lits_000, CPU, `--roi_subset aorta
portal_vein_and_splenic_vein`): 22 s wall, ~4 cores; lits_000 aorta 157 HU / portal vein 170 → portal venous.
gpu `L3_sizeSmall_rep2` healthy (epoch ~687/1000, training ETA 20:34, test → ~21:20).
Decision: cpu **`L1c_phase`** (`nnunet/phase_segment.sh`, new: resumable TotalSegmentator loop over the 111 test
images on the CPU, then `nnunet/phase_eval.py`, new: vessel median HU on the one-voxel-eroded masks, the pool's
phase rule `liver_metrics.phase_of`, tumour Dice per phase per group from the L3 `size/cases.csv`). gpu: keep training.
Reasons: L1c on CPU costs no GPU time and runs beside the training (~4 cores, nice 10, far below the 12-worker cap),
so the "only if the gpu would idle" condition is moot: it never touches the GPU. Descriptive only; nothing is chosen
from it. Fake-tested on lits_000 (+ a missing case listed, not guessed).
Assumptions: larger scans (up to ~1000 slices) take ≤ 2-3 min each → whole loop ≤ ~2 h. phase_eval reads
size/cases.csv as it is when it runs; re-run it (seconds) after the final size eval adds sizeSmall_rep2.
Alternatives considered: running TotalSegmentator on the GPU after 21:20 (faster, but needs nothing the CPU cannot do
and would compete with the test predictions' timing); skipping L1c (it is cheap now).
Started: cpu `L1c_phase` (`$PROJ/logs/L1c_phase_20261128_190619.log`, ~1-2 h). Next: gpu Small_rep2 end (~21:20) →
cpu final `size_eval.py`, then re-run `phase_eval.py`, then the final summary early (no GPU work left) and `ap stop`.

### s45 2026-11-28 19:00, event check
Saw: gpu `L3_sizeSmall_rep2` healthy (D104 f7, epoch 666/1000, 17.3 s/epoch, GPU 98 %, no error lines, loss not
NaN; status-file training ETA 20:34, test → ~21:20). cpu lane idle (L3_size_eval done in s44). Disk 2.3 P free.
Decision: gpu: keep training. cpu: **`L1c_ts_install`**: create `$PROJ/venv-ts`, `pip install TotalSegmentator`,
download its `total` weights into `$PROJ/totalseg_weights` (TOTALSEG_HOME_DIR; home is wiped). No inference, no GPU.
Reasons: from ~21:20 the gpu lane idles with ~8 h left and no declared training arm (s44); MISSION allows L1c then,
"only if it needs nothing beyond pip + its weight download". Installing now on the idle cpu lane answers that
question and saves ~20 min of gpu-idle time later; it does not run L1c itself (earlier sessions only rejected
*running* L1c while the gpu was busy).
Assumptions: PyPI and the TotalSegmentator weight server are reachable (PyPI checked: 200); install + weights < 1 h.
Alternatives considered: waiting for the gpu end to install (wastes gpu-idle time); skipping L1c (decided at ~21:20
by the next session if the install fails or the inference estimate exceeds ~5 h).
Started: cpu `L1c_ts_install` (log below). Next wake: the gpu job end (~21:20).

### s44 2026-11-28 15:50, event job_finished (L3_size_eval)
Saw: cpu `L3_size_eval` exit 0 after 0.07 h (`$PROJ/logs/L3_size_eval_20261128_153926.log`; the 1 "error" line is
table text). **Final declared primary, 2 runs each: sizeLarge (0.421) − sizeRand (0.410) saved +0.011 [−0.010,
+0.031] p 0.14, ccPost +0.015 [−0.006, +0.036] p 0.058 → not met** (CI includes 0): no evidence that training on
large synthetic tumours helps beyond a random 590-volume subset. Secondary: sizeLarge vs ccAucRepair +0.029 [+0.013,
+0.046] / +0.034 ccPost; sizeRand vs ccAucRepair +0.018 [+0.003, +0.035] / +0.019 ccPost (both 590-subsets ≥ full
999 ccAucRepair: not declared, a hint only); vs baseline sizeLarge +0.118 / +0.056 ccPost, sizeRand +0.108 / +0.041.
Recall by lesion size: Large ≈ Rand ≈ baseline in every bin (Rand_rep2 a bit lower at 1-10 ml, 0.60). Large runs
differ 0.004, Rand runs 0.031. Data note: lits_091 (tumour-free reference) gets tumour Dice nan for sizeLarge_rep2 +
ccPost (empty prediction vs empty reference = nan, same convention as predict_test.py / all earlier evals); the
group mean then takes the other run's 0.0 for that case (slightly against sizeLarge), the single-run row shows nan.
Left as is (consistent convention; changing it now would change every earlier table).
gpu `L3_sizeSmall_rep2` healthy (D104 f7, epoch 13, 17.4 s/epoch, GPU 100 %, status-file training ETA 20:29, test
→ ~21:15).
Decision: gpu: keep training. cpu: nothing to start (the last size eval needs sizeSmall_rep2's predictions).
Reasons: MISSION L3; nothing on the cpu lane is waiting. Timing for the next session: if sizeSmall_rep2 ends by
~21:30, ~8 h remain; a 7-h arm would end ~04:30, after the final session starts (04:20) and with < 1 h margin to
05:20 → do **not** start another training arm (also no declared, non-test-driven candidate exists); take L1c
(contrast phase, optional, MISSION) on the gpu lane only if it installs with pip + weights alone and fits in ~5 h;
otherwise run the final size eval and write the final summary early.
Assumptions: training speed holds (17.4 s/epoch → ~4.8 h), so the status-file ETA is right and s43's ~22:50 was
conservative.
Alternatives considered: changing the empty/empty Dice convention (rejected, see above).
Started: nothing. Wake-up set 19:00 (health check); the job end wakes the next session anyway.

### s43 2026-11-28 15:45, event job_finished (L3_sizeRand_rep2)
Saw: gpu `L3_sizeRand_rep2` exit 0 after 7.06 h (`$PROJ/logs/L3_sizeRand_rep2_20261128_083422.log`; the 3 "error"
lines are table text). D104 f6, 1000 epochs (training done 13:32), real val Dice liver 0.848 / tumour 0.348 (f3
0.848 / 0.373), 111/111 test predictions. **Test 111 tumour Dice 0.395 vs baseline 0.303: +0.093 [+0.063, +0.124]
p 5e-7** (sizeRand f3 0.426: runs differ 0.031, like ccAucRepair 0.022 / posRepair 0.028; sizeLarge runs only
0.004); liver Dice 0.866 (−0.007); lesion recall 0.379, recall >= 1 ml 0.705; FP pieces/case 8.4, FP ml/case 4.1;
thesis 40: +0.057 [+0.008, +0.111].
Decision: cpu **`L3_size_eval`** (`nice -n 10 python nnunet/size_eval.py --workers 12`): the declared primary on 2
runs each, final. gpu **`L3_sizeSmall_rep2`** (`liver_arm.sh ccAucRepair_sizeSmall_rep2 104 --same-as
ccAucRepair_sizeSmall`, ~7 h → ~22:50 Sat), the last GPU arm.
Reasons: MISSION L3 names sizeSmall_rep2 as the default for the remaining time, "or a follow-up that L2's frozen test
result motivates"; L2 was null (s32), so no L2 follow-up exists. Choosing anything else now (e.g. a 3rd Large or
Rand run because the primary is borderline) would be choosing from test, which the hard rules forbid. sizeSmall_rep2
also makes every size arm 2 runs. After it ~6.5 h remain: no further 7-h arm fits (would end ~05:50, past the
05:20 deadline); the gpu lane may then take L1c (contrast phase, optional) if it fits in ~5 h.
Assumptions: `--same-as` reuses the sizeSmall ids and takes the next free D104 fold (f7).
Alternatives considered: sizeLarge_rep3 / sizeRand_rep3 (test-driven, rejected); ccAucRepair_rep3 to test "590
subset beats full 999" (that question came from test numbers, not declared; noted for the user instead); idling the
GPU (wastes the paid session).
Started: gpu `L3_sizeSmall_rep2`, cpu `L3_size_eval` (log paths in the NOTES Log).

### s42 2026-11-28 08:40, event job_finished (L3_size_eval)
Saw: cpu `L3_size_eval` exit 0 after 0.07 h (`$PROJ/logs/L3_size_eval_20261128_083422.log`; the 1 "error" line is
table text). sizeLarge now 2 runs (mean 0.421). **Primary sizeLarge (2) − sizeRand (1): saved −0.005 [−0.021, +0.012]
p 0.89, ccPost −0.002 [−0.019, +0.015] p 0.52 → not met** (Rand still 1 run). Secondary sizeLarge (2) vs ccAucRepair
(2) +0.029 [+0.013, +0.046] saved / +0.034 [+0.017, +0.051] ccPost; vs baseline +0.118 / +0.056 (ccPost). Recall by
lesion size: sizeLarge ≈ sizeRand ≈ baseline in every bin. gpu `L3_sizeRand_rep2` healthy (D104 f6, epoch 13, 17.5
s/epoch, GPU 99 %, training ETA 13:26, test → ~14:10).
Decision: gpu: keep training. cpu: nothing to start.
Reasons: MISSION L3 order; the next size eval needs Rand_rep2's test predictions. L1c only for an idle gpu lane.
Assumptions: the job end (and the s41 wake-up at 10:04) wake the next session.
Alternatives considered: deciding the last arm now (deferred to Rand_rep2's end, as declared in s39/s41).
Started: nothing. Next: Rand_rep2 ends (~14:10) → cpu `size_eval.py` (primary on 2 runs each), gpu last 7-h arm.

### s41 2026-11-28 08:35, event job_finished (L3_sizeLarge_rep2)
Saw: gpu `L3_sizeLarge_rep2` exit 0 after 7.07 h (`$PROJ/logs/L3_sizeLarge_rep2_20261128_012916.log`; the 3 "error"
lines are table text). D104 f5, 1000 epochs, real val Dice liver 0.856 / tumour 0.404 (f2 0.853 / 0.399), 111/111 test
predictions. **Test 111 tumour Dice 0.423 vs baseline 0.303: +0.120 [+0.090, +0.153] p 2e-12** (sizeLarge f2 0.419:
the two sizeLarge runs differ by only 0.004, unlike ccAucRepair 0.022 / posRepair 0.028); liver Dice 0.876; lesion
recall 0.423, recall >= 1 ml 0.781; FP pieces/case 2.4 (f2 2.8), FP ml/case 16.7; thesis 40: +0.113 [+0.060, +0.175].
Decision: gpu **`L3_sizeRand_rep2`** (`liver_arm.sh ccAucRepair_sizeRand_rep2 104 --same-as ccAucRepair_sizeRand`,
~7 h → ~15:40). cpu **`L3_size_eval`** (`nice -n 10 python nnunet/size_eval.py --workers 12`: sizeLarge now 2 runs).
Reasons: MISSION L3 order, declared 2026-11-26 (rep2 of Large and Rand whatever the results). Primary stays
undecidable until Rand_rep2. After it ~13.6 h remain: one last 7-h arm (sizeSmall_rep2 or a follow-up), chosen at
~15:40 from val/declared reasons only.
Assumptions: `--same-as` reuses the sizeRand ids and takes the next free D104 fold (f6).
Alternatives considered: none (order fixed in advance).
Started: gpu `L3_sizeRand_rep2`, cpu `L3_size_eval` (log paths in the NOTES Log).

### s40 2026-11-28 01:35, event job_finished (L3_size_eval)
Saw: cpu `L3_size_eval` exit 0 after 0.06 h (`$PROJ/logs/L3_size_eval_20261128_012916.log`, no errors); summary
now has sizeSmall: vs sizeRand −0.320 [−0.386, −0.254] saved / −0.331 ccPost, vs ccAucRepair −0.286 / −0.296, vs
baseline −0.197 / −0.274. Per size bin sizeSmall finds part of the large lesions (recall 10-100 ml 0.45, 100+ ml
0.77) but covers almost none of their volume (0.01 / 0.00; baseline 0.70 / 0.58): it marks only small specks of a
large lesion. Primary Large − Rand unchanged (1 run each, not met). gpu `L3_sizeLarge_rep2` healthy (D104 f5,
epoch 11, pseudo Dice 0.50, GPU 99 %, training ETA 06:22, test → ~07:10).
Decision: gpu: keep training. cpu: nothing to start.
Reasons: MISSION L3 order; the next size eval needs Large_rep2's test predictions; L1c only for an idle gpu lane.
Assumptions: the job end (and the s39 wake-up at 02:59) wake the next session.
Alternatives considered: L1c on cpu now (rejected, MISSION: only if the gpu would idle).
Started: nothing. Next: Large_rep2 ends (~07:10) → cpu `size_eval.py`, gpu `ccAucRepair_sizeRand_rep2 104 --same-as ccAucRepair_sizeRand`.

### s39 2026-11-28 01:30, event job_finished (L3_sizeSmall)
Saw: gpu `L3_sizeSmall` exit 0 after 7.07 h (`$PROJ/logs/L3_sizeSmall_20261127_182417.log`; the 3 "error" lines are
table text). D104 f4, 589 volumes, 1000 epochs (training done 23:24), final pseudo Dice liver 0.91 / tumour 0.05,
real val mean Dice 0.479 (sizeLarge 0.626), 111/111 test predictions. **Test 111 tumour Dice 0.106 vs baseline
0.303: −0.197 [−0.266, −0.130] p 1e-6** (median 0.012); liver Dice 0.890 (+0.017); lesion recall 0.269, recall
>= 1 ml 0.427 (baseline ~0.78); FP pieces/case 8.3, FP ml/case 0.9; thesis 40: −0.187 [−0.301, −0.071].
Training only on small synthetic tumours (median 0.3 ml per volume) makes the model miss real lesions of every
size, including the large ones: a strong, one-run, negative result (far beyond the 0.02-0.04 run-to-run spread).
Decision: gpu **`L3_sizeLarge_rep2`** (`liver_arm.sh ccAucRepair_sizeLarge_rep2 104 --same-as ccAucRepair_sizeLarge`,
~7 h → ~08:35 Sat). cpu **`L3_size_eval`** (`nice -n 10 python nnunet/size_eval.py --workers 12`: adds sizeSmall,
fills the secondary sizeSmall rows).
Reasons: MISSION L3 order, declared 2026-11-26 (rep2 of Large and Rand whatever the first results say). Time:
Large_rep2 ~08:35, Rand_rep2 ~15:40, then ~13.6 h left: one more 7-h arm fits (~22:45), the choice (sizeSmall_rep2
vs a follow-up) is made at ~15:40 and recorded then; a further arm after that would end past the deadline.
Assumptions: `--same-as` reuses the sizeLarge ids and picks the next free D104 fold (f5).
Alternatives considered: dropping sizeSmall_rep2 now because the first run is so far below (deferred: decided at
~15:40; MISSION allows it as the remaining-time default).
Started: gpu `L3_sizeLarge_rep2`, cpu `L3_size_eval` (log paths in the NOTES Log).

### s38 2026-11-27 18:30, event job_finished (L3_size_eval)
Saw: cpu `L3_size_eval` exit 0 after 0.06 h (`$PROJ/logs/L3_size_eval_20261127_182417.log`, no errors);
`reports/data/test_eval_liver/size/summary.md` now has sizeLarge + sizeRand (1 run each). **Primary (declared)
sizeLarge − sizeRand: saved −0.006 [−0.027, +0.013] p 0.89, ccPost +0.004 [−0.015, +0.022] p 0.38 → not met**
(and only 1 run each; the rule needs 2). Secondary: sizeRand vs ccAucRepair (2-run mean) +0.034 [+0.019, +0.051]
saved / +0.035 [+0.021, +0.052] ccPost; sizeRand ccPost 0.438, sizeLarge ccPost 0.442. Lesion recall per size bin:
sizeRand ≈ sizeLarge ≈ baseline (0.1-1 ml 0.26, 1-10 ml 0.67, 10-100 ml 0.97). So far both 590-volume subsets beat
the full 999-volume ccAucRepair: a smaller, shorter-per-volume training set? (to be read after rep2s, not now).
gpu `L3_sizeSmall` healthy (D104 f4, epoch 8, pseudo Dice 0.41, training ETA 23:18, then test → ~00:05-01:30).
Decision: gpu: keep training. cpu: nothing to start.
Reasons: MISSION L3 order; the next eval needs sizeSmall's test predictions; L1c only if the gpu idles.
Assumptions: the s37 wake-up (19:54) and the job end wake the next session.
Alternatives considered: L1c on cpu now (rejected, MISSION: only for an idle gpu lane).
Started: nothing. Next: sizeSmall ends → cpu `size_eval.py`, gpu `ccAucRepair_sizeLarge_rep2 104 --same-as ccAucRepair_sizeLarge`.

### s37 2026-11-27 18:25, event job_finished (L3_sizeRand)
Saw: gpu `L3_sizeRand` exit 0 after 7.06 h (`$PROJ/logs/L3_sizeRand_20261127_111908.log`; the 3 "error" lines are
table text). D104 f3, 1000 epochs (training done 16:19), real val Dice liver 0.848 / tumour 0.373 (sizeLarge 0.853 /
0.399), 111/111 test predictions. **Test 111 tumour Dice 0.426 vs baseline 0.303: +0.123 [+0.094, +0.153] p 4e-12**;
liver Dice 0.872; lesion recall 0.429, recall >= 1 ml 0.767; FP pieces/case 9.5 (sizeLarge 2.8, baseline 67/46);
thesis 40: +0.101 [+0.052, +0.157]. One run: sizeRand (0.426) ≥ sizeLarge (0.419), so the first pair does not point
to "large tumours help"; a random 590-volume subset of the ccAucRepair labels also scores above full ccAucRepair
(0.403 / 0.381). Single repaired runs varied 0.02-0.04, so this is not read as anything before the rep2 runs.
Decision: gpu **L3 `ccAucRepair_sizeSmall`** (`liver_arm.sh ccAucRepair_sizeSmall 104 --ids .../size/ids_sizeSmall.json`,
~7 h → ~01:30 Sat). cpu **`L3_size_eval`** (`nice -n 10 python nnunet/size_eval.py --workers 12`; fills the primary
sizeLarge vs sizeRand row, 1 run each, still not decisive by the declared rule).
Reasons: MISSION L3 order (declared 2026-11-26; nothing chosen from test). Remaining after sizeSmall: Large_rep2
(~08:30 Sat), Rand_rep2 (~15:30 Sat), then ~13.8 h to the deadline: sizeSmall_rep2 (~22:30 Sat) fits; a 4th 7-h arm
after it would end ~05:30, past the deadline (do not start it).
Assumptions: liver_arm.sh picks the next free D104 fold (f4).
Alternatives considered: none (order fixed in advance).
Started: gpu `L3_sizeSmall`, cpu `L3_size_eval` (log paths in the NOTES Log).

### s36 2026-11-27 11:25, event job_finished (L3_size_eval)
Saw: cpu `L3_size_eval` exit 0 after 0.06 h (`$PROJ/logs/L3_size_eval_20261127_111908.log`, no errors);
`reports/data/test_eval_liver/size/summary.md` now has sizeLarge (1 run): saved 0.419 / ccPost 0.442. Secondary
(declared): sizeLarge vs ccAucRepair (2-run mean) saved +0.027 [+0.005, +0.049] p 0.009, ccPost +0.039 [+0.019,
+0.061] p 7e-4; vs baseline saved +0.117 [+0.086, +0.149], ccPost +0.061 [+0.035, +0.090]. Lesion recall by size:
sizeLarge ≈ baseline in every bin (0.1-1 ml 0.27 vs 0.26, 1-10 ml 0.70 vs 0.68, 100+ ml 0.82 vs 0.98): the gain is
not more lesions found but far fewer FP pieces (2.8 vs 67/46 per case). Primary (vs sizeRand) still open.
gpu `L3_sizeRand` healthy (D104 f3, epoch 5, training ETA ~16:11, then test → ~17:00).
Decision: gpu: keep training. cpu: nothing to start.
Reasons: MISSION L3 order; the next eval needs sizeRand's 111 test predictions; L1c only if the gpu idles.
Assumptions: the s35 wake-up (12:49) and the job end wake the next session.
Alternatives considered: L1c on cpu now (rejected, MISSION: only for an idle gpu lane).
Started: nothing. Next: sizeRand ends → cpu `size_eval.py`, gpu `ccAucRepair_sizeSmall`.

### s35 2026-11-27 11:20, event job_finished (L3_sizeLarge)
Saw: gpu `L3_sizeLarge` exit 0 after 7.06 h (`$PROJ/logs/L3_sizeLarge_20261127_041352.log`; the 3 "error" lines are
table text). D104 f2, 1000 epochs (training done 09:12, real val Dice 0.626), 111/111 test predictions.
**Test 111 tumour Dice 0.419 vs baseline 0.303: +0.117 [+0.086, +0.149] p 1e-11** (highest single liver run so far;
ccAucRepair runs 0.403 / 0.381); liver Dice 0.872 (±0); lesion recall 0.430 (baseline 0.422/0.443), recall ≥ 1 ml
0.771; FP pieces/case 2.8 (baseline 67/46), precision 0.51; thesis 40: +0.106 [+0.052, +0.170].
`$nnUNet_results/test_eval_liver_ccAucRepair_sizeLarge/summary.md`. One run only: not a claim (single repaired runs
varied 0.02-0.04); the primary comparison needs sizeRand (+ rep2 of both).
Decision: gpu **L3 `ccAucRepair_sizeRand`** (`liver_arm.sh ccAucRepair_sizeRand 104 --ids .../size/ids_sizeRand.json`,
~7 h → ~18:30). cpu **`L3_size_eval` = `nice -n 10 python nnunet/size_eval.py --workers 12`** (adds sizeLarge to the
declared tables; only descriptive until sizeRand exists).
Reasons: MISSION L3 order (declared 2026-11-26, nothing chosen from test).
Assumptions: liver_arm.sh picks the next free fold of D104 (f3) itself as for sizeLarge.
Alternatives considered: none (order fixed in advance).
Started: gpu `L3_sizeRand`, cpu `L3_size_eval` (log paths in the NOTES Log).

### s34 2026-11-27 06:00, event job_finished (L3_size_eval_warm)
Saw: cpu `L3_size_eval_warm` exit 0 after 0.21 h (`$PROJ/logs/L3_size_eval_warm_20261127_054701.log`, no errors);
`reports/data/test_eval_liver/size/{summary.md, cases.csv}` with the 4 existing runs only (all size groups "none
yet"). Numbers match the known ones: baseline mean 0.3027 saved / 0.3810 ccPost, ccAucRepair mean 0.3921 / 0.4032
(runs 0.4028 / 0.3814) → cache valid. gpu `L3_sizeLarge` healthy (epoch 334 at 05:54, 17.4 s/epoch, EMA pseudo
Dice 0.725, training ETA 09:07, then test predictions → ~09:50).
Decision: gpu: keep training. cpu: nothing to start (the next L3 eval needs sizeLarge's 111 test predictions).
Committed the warm-up output (small tables, no images).
Reasons: MISSION L3 order; L1c is only for an idle gpu lane.
Assumptions: the job end of L3_sizeLarge wakes the next session (supervisor alive).
Alternatives considered: L1c contrast phase on the cpu lane now (MISSION: only if the gpu would idle; rejected).
Started: nothing, because nothing waits on the cpu lane. Next: sizeLarge ends → cpu `size_eval.py`, gpu `sizeRand`.

### s33 2026-11-27 05:45, event check
Saw: gpu `L3_sizeLarge` healthy (D104 f2, epoch ~300/1000 at 05:44, 17.3 s/epoch, EMA pseudo Dice 0.724, no
errors; training ETA ~09:06, then 111 test predictions → ~09:50). cpu idle since L2.
Decision: cpu: **wrote `nnunet/size_eval.py`** (the L3 eval, before any L3 result): groups baseline (101 all/all_rep2),
ccAucRepair (104 ccAucRepair/_rep2), sizeLarge/sizeRand/sizeSmall (+_rep2), runs found by arm name in arms.json and
used only once all 111 test predictions exist; group score per case = mean of its runs; saved + ccPost. Comparisons
exactly as MISSION L3: primary sizeLarge vs sizeRand ("large tumours help" if diff > +0.01, CI > 0, 2 runs each),
secondary sizeSmall vs sizeRand, each size arm vs ccAucRepair and vs baseline, single size runs vs baseline
(descriptive), lesion recall/coverage by L1 size bins. Fake-tested on 3 cases: scores + coverage identical to the L1
caches (101:0, 104:1, both variants); comparison path exercised with stand-in groups. Started cpu
`L3_size_eval_warm` (the 4 existing runs, fills the per-run cache; re-run after each L3 arm only measures the new run).
gpu: keep training.
Reasons: MISSION L3 ("write a small eval script ... rather than ad-hoc numbers", declared before results).
Assumptions: the arm names used by later sessions are exactly `ccAucRepair_size{Large,Rand,Small}` and `..._rep2`
(MISSION order); if renamed, edit GROUPS.
Alternatives considered: extending predict_test.py eval (its baseline logic is fixed to 101:0/1 and has no group
means or size bins; a separate script keeps the existing outputs untouched).
Started: cpu `L3_size_eval_warm` (`$PROJ/logs/L3_size_eval_warm_20261127_054701.log`, ~10-20 min). After each L3
arm: `nice -n 10 python nnunet/size_eval.py --workers 12` on the cpu lane.

### s32 2026-11-27 04:15, event job_finished (L2_liver_screen)
Saw: cpu `L2_liver_screen` exit 0 after 0.75 h (`$PROJ/logs/L2_liver_screen_20261127_032710.log`),
`reports/data/post_rules/liver_val_probs/summary.md` (20 val, 101:0 / 101:1; argmax of the probabilities = saved
maps in 40/40 cases). **Alone, every probability rule hurts in both runs**: tumThr0.3 −0.004/−0.015, tumThr0.1
−0.017/−0.039, thr0.3 −0.004/−0.014, grow0.1 −0.011/−0.030, growT0.2 −0.006/−0.022, control dilateT1 −0.004/−0.007
(lower thresholds raise lesion recall 0.28→0.35 / 0.37→0.43 but add FP pieces). **On top of ccPost (the liver
reference) none adds**: vs ccPost f0 / f1 tumThr0.3 +0.003/−0.014, tumThr0.2 +0.002/−0.023, thr0.3 +0.005/−0.010,
thr0.1 +0.008/−0.018, grow0.1 +0.008/−0.017, grow0.05 +0.009/−0.018, growT0.2 +0.003/−0.022, dilateT1 −0.021/−0.028.
All "+ccPost" rows are "promising" vs saved only because ccPost is. **No rule is promising vs ccPost** → by MISSION L2
("a rule that does not add to ccPost is not a finding for the liver") the frozen set is **empty**: no L2 test
evaluation. Contrast with pancreas (thr0.1 +0.02 confirmed): the liver's miss is small lesions the model gives low
probability *and* that sit among FP candidates, so lowering the threshold trades recall for FP; the pancreas's miss
was under-segmentation of one organ, which a lower threshold fixes. Ledger: section "Liver probability rules (L2)".
gpu `L2_liver_probs`: val probs done, test probs fold 0 at 55/111 files, fold 1 not started (~3 h left).
Decision: gpu: **kill `L2_liver_probs`** (no frozen rule needs test probabilities; the 55 partial fold-0 test files
are left on disk, not deleted, `--continue_prediction` can finish them later) and **start L3 `ccAucRepair_sizeLarge`**
(`liver_arm.sh ccAucRepair_sizeLarge 104 --ids .../size/ids_sizeLarge.json`, ~7 h → ~11:30). cpu: nothing waits
(the L3 eval script is written in a later session while sizeLarge trains, before any L3 result).
Reasons: MISSION L2/L3; test is never read for a decision, and with nothing frozen the test probabilities have no
use; the saved ~3 GPU h go to L3 (spare grows from ~12 h to ~15 h, enough for `_sizeSmall_rep2` plus a follow-up).
Assumptions: killing the prediction mid-case leaves at most one incomplete output (nnU-Net writes after export;
--continue_prediction would redo it). D104 preprocessed with 1019 pkl (liver_arm.sh checks).
Alternatives considered: let the test probs finish for a descriptive (non-confirmatory) test table of all rules
(3 GPU h for numbers that cannot support a claim and would invite reading test for selection; rejected); a stricter
"vs ccPost" re-screen with other thresholds (forking paths on 20 cases after a clear null; rejected, recorded).
Started: gpu `L3_sizeLarge` (log path in the NOTES Log).

### s31 2026-11-27 03:25, event check
Saw: gpu `L2_liver_probs` healthy: val probabilities fold 0 20/20 (02:44-03:05, ~21 min/run), fold 1 on its 20th
case at 03:25; then the 111 test cases per run. At ~1 min/case the test part is ~2 h/run → gpu end ~07:30 (not
~06:00 as s30 estimated). Disk 2.0 PB free. cpu idle.
Decision: cpu **`L2_liver_screen` = `post_rules.py --target liver --probs --workers 12`** (MISSION L2 val screen,
rules from s29, both runs, alone and +ccPost, ledger) as soon as fold 1's 20th file exists. gpu: keep running; L3
sizeLarge starts when it ends.
Reasons: MISSION L2 order; the screen needs only val probabilities, so it runs in parallel with the test prediction.
Assumptions: 12 workers do not slow the GPU prediction much (prediction, not training; nnU-Net's export workers use
a few cores). L3 start slips ~1.5 h; remaining L3 plan (5 arms × ~7 h = 35 h from ~07:30 → ~Sat 18:30 + spare)
still fits before the deadline (Sun 05:20).
Alternatives considered: stop the gpu job after val and run test probs later only if a frozen rule needs them
(saves ~4 GPU h if nothing is promising, but would need a second prediction job later and stalls the GPU lane
while the screen runs); kept the chain as declared in s30.
Started: cpu `L2_liver_screen` (log path in the NOTES Log).

### s30 2026-11-27 02:45, event job_finished (pancreas_all_rep3)
Saw: pancreas_all_rep3 exit 0 after 7.4 h (`$PROJ/logs/pancreas_all_rep3_20261126_191859.log`; the 2 "error" lines
are table text). D102 f2, 1000 epochs, final val Dice 0.306 (status file). **Test 238 tumour Dice 0.165 vs baseline
mean 0.177: −0.012 [−0.025, +0.001] p 0.095**; vs 102:0 −0.018 [−0.033, −0.003], vs 102:1 −0.007 [−0.021, +0.007].
Pancreas Dice 0.172 (0.209 / 0.173), lesion recall 0.463 (0.550 / 0.521), FP pieces/case 7.3 (17.0 / 5.3).
`$nnUNet_results/test_eval_pancreas_all_rep3/summary.md`.
**Verdict by the s26 declaration:** |rep3 − baseline mean| = 0.012 ≤ 0.015 → the pancreas baseline is stable within
the declared bound; "repaired arms vary more than the baseline" (minLesRepair runs 0.037 apart) holds on both organs.
Caveat to report: the three pancreas baseline runs span 0.183 / 0.172 / 0.165 (range 0.018, vs liver 0.004), so the
pancreas run noise is larger than the liver's and the 0.01 noise floor is tight there. Not added to any baseline mean.
Decision: gpu **L2 `L2_liver_probs` = `predict_val_probs.sh 101 0 1 && predict_test_probs.sh 101 0 1`** (MISSION
L2; val ~15 min/run, test ~1-1.5 h/run → ~3 h, end ~06:00). cpu: nothing until the val probabilities exist; the
next session (gpu job end) runs the L2 screen `post_rules.py --target liver --probs` on the cpu lane (~110 s/case
× 40 ≈ 75 min at 1 worker; parallel). L3 starts on the gpu right after L2's job.
Reasons: MISSION liver extension order; no pancreas GPU work left.
Assumptions: liver test probability files fit easily (2.0 PB free); test probs are predicted now (before the screen)
as MISSION chains it, so L3 is not delayed by an extra gpu job later.
Alternatives considered: val probs only (saves ~2.5 GPU h if nothing is promising; rejected in s29, L3 time fixed).
Started: gpu `L2_liver_probs` (log path in the NOTES Log).

### s29 2026-11-26 21:45, event job_finished (L1_liver_failure_v2)
Saw: L1 v2 exit 0 after 0.37 h (`$PROJ/logs/L1_liver_failure_v2_20261126_212227.log`; the 1 "error" line is table
text), `reports/data/test_eval_liver/failure/{summary.md, cases.csv, lesions.csv}`, 709 real lesions / 101 tumour
cases. **Lesion recall by real size** (all runs alike): < 0.1 ml ~0.02, 0.1-1 ml 0.17-0.28, 1-10 ml 0.60-0.69,
10-100 ml 0.86-0.99, ≥ 100 ml 0.73-1.00 → the misses are small lesions; ccPost hardly changes recall. **Tumour Dice
by case burden**, baseline saved → ccPost: 0-10 ml ~0.10 → ~0.21, 10-100 ml ~0.44 → ~0.54, 100+ ml ~0.59 → ~0.61
(the gain is FP removal in small/medium-burden cases). ccReject (101:2): best at 0-10 ml (0.282), worst at 100+ ml
(0.464; ≥ 100 ml lesion recall 0.73), consistent with fewer large-tumour volumes in its 343. **Vote** (majority of
101:0/1/3): saved 0.311 vs 3-run mean 0.302, **+0.009 [+0.006, +0.012]** p 7e-10 → declared criterion (> +0.01)
**not met** (CI > 0 but the gain is below the bar); ccPost +0.005 [+0.002, +0.008]. Into RESULTS.md.
gpu: pancreas_all_rep3 healthy (epoch 476 at 21:40, 17.2 s/epoch, train ETA 00:11, then test → ~02:55).
Decision: cpu: nothing to run (L2's screen needs the val probabilities). In-session code: `post_rules.py --target
liver --probs` (L2): rules tumThr0.3/0.2/0.1 (p(tumour) ≥ t → tumour), thr0.3/0.1 (liver+tumour threshold),
grow0.1/0.05, growT0.2/0.1, control dilateT1 (tumour dilation without probabilities), each alone and as
`<rule>+ccPost` (ccPost applied after), with a second table vs ccPost (same "promising" criteria, ccPost as
reference). Own cache/output dirs (`post_rules_val_probs`, `reports/data/post_rules/liver_val_probs`), so the s7
screen is untouched; pancreas + s7 liver `--tables-only` regenerate byte-identical (git diff empty). Fake test on one
liver val case with one-hot probabilities (+0.25 tumour in the liver): every rule changes what it should; ~110 s per
case for all rules. gpu after all_rep3: L2 `predict_val_probs.sh 101 0 1 && predict_test_probs.sh 101 0 1`, as
MISSION.
Reasons: MISSION L1 evaluation + L2 preparation; L1 says small lesions are the miss, which tumThr targets.
Assumptions: tumThr is defined globally (not only inside the predicted liver); ccPost after it removes pieces off the
liver. If a threshold floods the liver with tumour, ccPost (keeps the structure of the largest *liver* piece) can
empty the case: a real property of the rule, scored as is.
Alternatives considered: val probs only, test probs later only if a frozen rule needs them (saves ~2.5 GPU h if
nothing is promising); kept the MISSION chain (L3 time is fixed by the 5 declared arms, ~12 h spare either way).
Started: nothing (the all_rep3 end wakes the next session, which applies the s26 declaration and starts L2 gpu).

### s28 2026-11-26 21:22, event job_finished (L1_liver_failure)
Saw: L1 exit 0 after 0.32 h (`$PROJ/logs/L1_liver_failure_20261126_210047.log`; the 1 "error" line is table text).
**Bug: the run list was wrong.** `liver_failure.py` used 101:2 as all_rep3, but D101 `arms.json` folds are
0 all, 1 all_rep2, **2 ccReject**, 3 all_rep3 (101:2's saved Dice 0.382 = ccReject's known 0.382). So the 3-run
"baseline" vote was all + all_rep2 + ccReject and its section-3 numbers (none −0.005 vs 3-run mean; ccPost +0.0098
[+0.0016, +0.0182]) are invalid, not a result. Per-run rows of 101:0/101:1/103:0/104:0/104:1 are correct (e.g.
by burden, 101:0 saved 0-10 ml 0.106 → ccPost 0.216: ccPost's gain is in the small-burden cases; lesion recall
0.1-1 ml 0.24-0.28, 1-10 ml ~0.68, ≥10 ml ~0.95 for all runs), but are reported from the re-run only.
Decision: fixed `BASE3 = 101:0/1/3`, 101:2 kept as an extra run labelled ccReject, VERSION fail2 (invalidates the
caches); old output moved (not deleted) to `$nnUNet_results/test_eval_liver/failure_fail1_wrong_base3`. Fake test
on 2 cases ok. Re-run cpu `L1_liver_failure_v2` (~20 min). The declared criterion is unchanged (vote − 3-run mean >
+0.01, CI > 0); the declaration was made before any number, and I read the wrong numbers only on the wrong set, so the
re-run is still a clean test. gpu: pancreas_all_rep3 keeps running (epoch ~405, healthy); L2 next after it.
Reasons: MISSION L1; the vote must be of the three baseline runs as declared.
Assumptions: arms.json fold order is the truth (it matches the known ccReject score).
Alternatives considered: patching only the summary from the caches (caches lack 101:3: not possible).
Started: cpu `L1_liver_failure_v2` (log path in NOTES Log).

### s27 2026-11-26 20:50, event check
Saw: gpu pancreas_all_rep3 healthy: D102 f2 training log at epoch 304 at 20:49 (17.3 s/epoch, no NaN, 0 error lines;
stdout log lags by buffering), GPU 99 %, status-file train ETA 00:10, then test prediction → ~02:55. cpu idle.
Decision: nothing new; check wake at 00:40 (confirm the test prediction started after training).
Reasons: MISSION "Every session" step 3; no declared cpu analysis waits (s26).
Assumptions: none new.
Alternatives considered: none (s26 plan stands).
Started: nothing.

### planning 2026-11-26 21:05 (interactive session with the user, not a supervisor session)
User added **48 h** (deadline now Sun 29 Nov 05:20) and asked to go for the liver. Wrote MISSION.md "Liver
extension" (L1 failure analysis + 3-run vote, L2 liver probability rules on val → freeze → test, L3 tumour-size arms
sizeLarge/sizeRand/sizeSmall + rep2 of Large and Rand; L1c contrast phase optional), with the L1 and L3 comparisons
declared before any result. New `nnunet/liver_failure.py` (fake test 3 cases: 101:0 mean tumour Dice 0.313 = eval
CSV). Started cpu `L1_liver_failure` (`$PROJ/logs/L1_liver_failure_20261126_210047.log`, ~15-30 min). Supervisor
restarted (old deadline in `$AP_DIR/deadline.bak_fri`), `AP_MAX_SESSIONS=90`, log
`$PROJ/logs/autopilot_20261126_210106.log`. gpu pancreas all_rep3 untouched (s26 verdict still due). Next gpu after
it: L2 `predict_val_probs.sh 101 0 1 && predict_test_probs.sh 101 0 1`.

### s26 2026-11-26 19:25, event job_finished (liver_all_rep3)
Saw: liver_all_rep3 exit 0 after 7.04 h (`$PROJ/logs/liver_all_rep3_20261126_121504.log`; the 3 "error" lines are
table text). D101 f3, 1000 epochs, nnU-Net val (20 real) liver / tumour 0.856 / 0.305. **Test 111 tumour Dice 0.301
vs baseline mean 0.303: −0.001 [−0.009, +0.006] p 0.82**; vs 101:0 +0.001 [−0.010, +0.011], vs 101:1 −0.003
[−0.012, +0.006]. Liver Dice +0.004, recall 0.395 (0.422 / 0.443), FP pieces/case 60.6 (66.8 / 46.3).
`$nnUNet_results/test_eval_liver_all_rep3/summary.md`.
**Verdict by the s24 declaration:** |rep3 − baseline mean| = 0.001 ≤ 0.015 → the liver baseline is stable (three
runs 0.301 / 0.305 / 0.301, range 0.004); the larger spreads of the repeated repaired-label arms (ccAucRepair 0.022,
posRepair 0.028) are reported as a property of those arms (or chance with 2 runs each), not as general run noise.
Arm-vs-baseline differences of the liver study stay worded as before (noise floor 0.01 holds for the baseline).
Decision: gpu **`pancreas_all_rep3` = `pancreas_arm.sh all_rep3 102 --same-as all`** (D102 fold 2, no test probs,
~7.4 h like thickSlice → ~02:55 Fri, before the final session 04:20). cpu: nothing.
**Declared now, before any result:** same rule as s24 for pancreas: if |all_rep3 − pancreas baseline mean (0.177)|
> 0.015 on test tumour Dice, the pancreas baseline pair spread (0.011) was luck and the minLesRepair spread (0.037)
is read as ordinary run noise on pancreas; if ≤ 0.015, the "repaired arms vary more than the baseline" pattern holds
on both organs. Not added to any existing baseline mean; no arm chosen from it. If it is not finished when the final
session starts, the final session reports it as unfinished (no GPU start then).
Reasons: the only remaining open question the results' wording depends on is whether the larger arm spread is
organ-general; the pancreas baseline spread rests on one pair. It fits the remaining time (10 h) with ~1.4 h margin;
the user granted the full B200 until Friday. Liver posRepair_rep3 considered: its 2-run range (0.028) already
exceeds the liver baseline range many times, so a 3rd run cannot change the wording.
Assumptions: the generic branch of pancreas_arm.sh registers all_rep3 as D102 fold 2 (arms.json now: all, all_rep2)
and its eval compares a D102 run against 102:0/102:1 like the other arms; 7.4 h as thickSlice (no probabilities).
Alternatives considered: summary early + stop (saves ~8 GPU h but leaves the pancreas half of the noise question
open); pancreas minLesRepair_rep3 (same reasoning as posRepair_rep3); a run with test probabilities (+~0.5 h, not
needed for the declared question, cuts the margin).
Started: see NOTES Log for log path.

### s25 2026-11-26 12:35, event job_finished (B1p_pancreas_prepost_minLes_rep2)
Saw: B1p rep2 exit 0 after 0.29 h (`$PROJ/logs/B1p_pancreas_prepost_minLes_rep2_20261126_121504.log`, 0 error
lines). Declared s14/s21, pancreas test 238. **114:1 alone:** M1 minLesRepair saved vs baseline+minLes +0.023
[+0.008, +0.039] p 0.026 (pre better), M2 +0.022, M3 +0.029. **Per-case mean 114:0/114:1:** M1 +0.005 [−0.008,
+0.017] p 0.62 (within ±0.02: equivalent), M2 +0.003 [−0.009, +0.016] (equivalent), M3 +0.011 [−0.001, +0.022] n.s.,
R1 +0.003, R2 +0.005 (within); pancreas Dice −0.008 [−0.014, −0.003]; lesion recall M1 0.45 → 0.48.
**Verdict by the s21 declaration:** runs have opposite signs (−0.014 / +0.023) and the 2-run mean CI includes 0 →
"pre ≠ post for minLes" does **not** stand; s21's M1 is within run-to-run spread. With liver pos (s23) this makes
both repeated pre arms agree with the working thesis on the 2-run mean: rule on labels ≈ same rule on predictions
(pancreas formally equivalent on M1/M2; liver Q1 lower bound −0.023 just misses). Single runs of a pre arm mislead in
both directions (spreads 0.028 / 0.037).
gpu: liver_all_rep3 healthy (epoch 56 at 12:32, 17.3 s/epoch, no NaN, 0 error lines; train ETA 17:04, then test
prediction → ~18:45).
Decision: cpu: nothing; gpu: keep running. The session woken by all_rep3's end applies the s24 declaration (|rep3 −
baseline mean| > 0.015 or not), then decides final summary early vs nothing more (no GPU run of ≤ ~9 h has a
question waiting; deadline Fri 05:20).
Reasons: MISSION "Every session"; no declared cpu analysis waits (all pre-vs-post comparisons are done for both
organs; all_rep3's analysis needs its predictions).
Assumptions: none new.
Alternatives considered: drafting the final summary now (better once all_rep3's noise-floor verdict is known, as it
decides the wording of every arm-vs-baseline difference).
Started: nothing (s24's 13:45 check wake still set; job end wakes the next session).

### s24 2026-11-26 12:20, event job_finished (pancreas_minLesRepair_rep2)
Saw: pancreas_minLesRepair_rep2 exit 0 after 7.4 h (`$PROJ/logs/pancreas_minLesRepair_rep2_20261126_044858.log`; the
2 "error" lines are table text). D114 f1 1000 epochs, nnU-Net val (43 real) pancreas / tumour 0.136 / 0.160 (f0
0.140 / 0.146). **M3-type test (238) vs baseline: tumour Dice 0.207 vs 0.177, +0.029 [+0.015, +0.044], p 3e-5**
(vs f0 +0.024, vs f1 +0.035); pancreas Dice −0.007 [−0.014, −0.000]; recall 0.529, FP pieces/case 1.61, FP ml 3.05.
f0 was −0.008 [−0.022, +0.006] → **the two minLesRepair runs differ by 0.037 per mean** (baseline pair 0.011). Same
pattern as liver: posRepair runs differ 0.028, ccAucRepair 0.022, liver `all` pair only 0.004. Every repeated pre arm
so far flips or shifts by more than the effect sizes. `$nnUNet_results/test_eval_pancreas_minLesRepair_rep2/summary.md`.
Decision: cpu `B1p_pancreas_prepost_minLes_rep2` = `pre_vs_post_pancreas.py --pre 114:1` then `--pre 114:0,114:1`
(s21 declaration; verdict next session). gpu: **`liver_all_rep3` = `liver_arm.sh all_rep3 101 --same-as all`** (D101
fold 3, ~6.3 h → ~18:45): a third liver baseline run. **Declared now, before any result:** its test tumour Dice vs
the 2-run baseline and vs each of 101:0 / 101:1 is reported; if |all_rep3 − baseline mean| > 0.015, the liver
baseline's 0.004 pair spread was luck and every arm-vs-baseline difference < ~0.03 in this project is read as
within run-to-run spread; if <= 0.015, the larger spread of the repeated pre arms (0.022 / 0.028) is a property of
the repaired-label arms (or chance) and is reported as such. No arm is chosen from it (it decides only how the
existing results are worded). It is not added to the baseline mean of any existing comparison (declared analyses
stay as declared).
Reasons: after this run ~17 h remain; no confirmed rule waits for a pre arm (MISSION B: tumTouch = ccRepair, pos 84
and minLes 131 done with rep2; pancreas pos 5 < 50). The one open question every result now depends on is the
run-to-run noise floor (NOTES: "noise floor too small for arm-vs-arm claims"), measured from a single baseline pair
per organ. Liver: the main study, cheaper (~6.3 h vs 7.5 h), ends well before the final session (04:20 Fri).
Assumptions: `liver_arm.sh` generic branch registers `all_rep3` as fold 3 of D101 via make_splits `--same-as all`
(append-only: folds 0-2 untouched; done the same way for posRepair_rep2); eval vs 101:0+101:1 works for a run of D101.
Alternatives considered: pancreas all_rep3 (larger spread 0.037 but 7.5 h, secondary organ); thickSlice_rep2 (its
val criterion failed, s12); nothing + summary early (leaves a cheap, decisive measurement undone with 17 h of GPU).
Started: see NOTES Log for log paths.

### s23 2026-11-26 05:25, event job_finished (B1_liver_prepost_pos_rep2)
Saw: B1_liver_prepost_pos_rep2 exit 0 after 0.54 h (`$PROJ/logs/B1_liver_prepost_pos_rep2_20261126_044858.log`, 0
error lines). Declared s10 comparisons, liver test 111. **113:1 alone:** Q1 posRepair saved vs baseline+pos +0.004
[−0.010, +0.018] p 0.18 (equivalent), Q2 +0.016 [+0.003, +0.029], Q3 +0.017 [+0.004, +0.030], R2 +0.009 n.s.
**Per-case mean 113:0/113:1:** Q1 −0.010 [−0.023, +0.002] p 0.15; Q2 +0.001 [−0.011, +0.012] (within ±0.02); Q3
+0.003 [−0.009, +0.013] (within); R2 +0.003 [−0.010, +0.015] (within); R1 −0.076.
**Verdict by the s20 declaration:** Q1 on the 2-run mean has a CI including 0 and the runs have opposite signs
(−0.024 / +0.004) → "pre ≠ post for pos" does **not** stand; s18's Q1 is reported as within run-to-run spread. On
the 2-run mean every pre-vs-post contrast with the post rule on both sides is within ±0.02: pos behaves as the working
thesis says (Q1's CI lower bound −0.023 just misses formal equivalence).
gpu: pancreas_minLesRepair_rep2 healthy (epoch 99 at 05:19, 17.3 s/epoch, no NaN, EMA 0.264; train ETA 09:39, then
238 test probs ~2.2 h → ~12:00 Thu).
Decision: cpu: nothing; gpu: keep running. When it ends: `pre_vs_post_pancreas.py --pre 114:1` and `--pre
114:0,114:1` (s21) on cpu, plus the arm's own eval. After that ~17 h remain; that session decides the last GPU use
(candidates: nothing + summary early, or one more run that the evidence asks for; it must end by ~04:00 Fri).
Reasons: MISSION "Every session"; no declared cpu work is waiting (the pancreas analyses need 114:1's predictions);
inventing analyses without a question is not useful.
Assumptions: none new.
Alternatives considered: start drafting the final summary now (better done once M1 rep2 is known; the final session
has 1 h and the s22-s24 entries hold the numbers).
Started: nothing (gpu busy; job end wakes the next session; health-check wake from s22 at 06:19 still set).

### s22 2026-11-26 04:50, event job_finished (liver_posRepair_rep2)
Saw: liver_posRepair_rep2 exit 0 after 7.0 h (`$PROJ/logs/liver_posRepair_rep2_20261125_214811.log`; the 3 "error"
lines are table text). D113 f1 1000 epochs, nnU-Net val (20 real) liver / tumour 0.859 / 0.328 (f0 0.853 / 0.283).
**Test 111 vs baseline: tumour Dice 0.320 vs 0.303, +0.017 [+0.004, +0.030], p 6e-4** (vs f0 +0.019, vs f1 +0.015);
liver Dice +0.011; FP ml/case 23.5 (baseline 35 / 41); recall 0.439. posRepair f0 was −0.011 [−0.024, +0.001]:
**the two posRepair runs differ by 0.028 per mean** (ccAucRepair pair 0.022, `all` pair 0.004) → the arm-vs-baseline
sign of posRepair is not reproducible; 2-run mean ≈ +0.003. `$nnUNet_results/test_eval_liver_posRepair_rep2/summary.md`.
Decision: as declared s21. gpu `pancreas_minLesRepair_rep2` = `PANCREAS_TEST_PROBS=1 pancreas_arm.sh
minLesRepair_rep2 114 --same-as minLesRepair` (~7.5 h → ~12:30 Thu). cpu `B1_liver_prepost_pos_rep2` =
`pre_vs_post_liver.py --rule pos --pre 113:1` then `--pre 113:0,113:1` (niced, 12 workers, ~30 min); verdict on Q1
by the s20 declaration (2-run mean CI excludes 0 and both runs same sign).
Reasons: s20/s21 declarations; both lanes busy; minLesRepair_rep2 ends ~17 h before the deadline.
Assumptions: the generic `<arm>_rep2` branch of pancreas_arm.sh registers fold 1 via `--same-as` (as thickSlice_rep2).
Alternatives considered: none new (plan fixed before the result).
Started: see NOTES Log for log paths.

### s21 2026-11-25 22:10, event job_finished (B1p_pancreas_prepost_minLes)
Saw: B1p exit 0 after 0.28 h (`$PROJ/logs/B1p_pancreas_prepost_minLes_20261125_214811.log`, 0 error lines;
`reports/data/post_rules/pancreas_test_pre_vs_post_minLes/summary.md`). Declared s14, pancreas test 238:
**M1 minLesRepair saved 0.169 vs baseline+minLes 0.183: −0.014 [−0.028, −0.000] p 0.039 → not equivalent, post
better** (CI upper bound at −0.000: barely); M2 (grow0.1+minLes on both) −0.015 [−0.031, −0.000] p 0.075; M3 −0.008
n.s.; R1 −0.016, R2 −0.011 n.s.; pancreas Dice −0.010 / −0.014; lesion recall 0.45 → 0.43 (M1), 0.52 → 0.43 (M2).
Meaning: on pancreas, as on liver pos (Q1 −0.024), the rule on the training labels does not replace the rule on the
predictions, for both weak rules whose repair touches ~100 labels. The pre arms learnt to predict fewer, not better,
tumour pieces. Both results are single runs and M1's margin is within the baseline's run-to-run spread (0.011).
gpu: liver_posRepair_rep2 healthy (epoch 34 at 21:58, 17.2 s/epoch, no NaN; train ETA ~02:36, + ~1 h predict → ~04:00 Thu).
Decision: **M1/M2 carry a claim (MISSION B) → `minLesRepair_rep2` runs after posRepair_rep2**: the session woken by
posRepair_rep2's end starts `ap start --lane gpu pancreas_minLesRepair_rep2 'PANCREAS_TEST_PROBS=1 bash
"$REPO/nnunet/pancreas_arm.sh" minLesRepair_rep2 114 --same-as minLesRepair'` (~7.5 h → ~12:00 Thu; probabilities
needed for M2) and on cpu `pre_vs_post_liver.py --rule pos --pre 113:1` then `--pre 113:0,113:1` (each ~15 min).
**Declared now, before minLesRepair_rep2 has any result:** M1-M3 re-run for 114:1 alone and for the per-case mean of
114:0/114:1 (`pre_vs_post_pancreas.py --pre 114:1`, `--pre 114:0,114:1`); "pre ≠ post for minLes" stands only if M1 on
the 2-run mean has a CI excluding 0 and both runs have the same sign; otherwise reported as within run-to-run spread.
Code (this session): `pre_vs_post_liver.py` / `pre_vs_post_pancreas.py` take `--pre` as one run or a comma list
(per-case mean), accept `<arm>_rep2` runs, and write non-default runs to `..._<runs>/`; also fixes a bug where
liver `--pre` other than the ARMS run still used the ARMS run in the comparisons. Fake test: all three committed
summaries re-run byte-identical; `--pre 113:0,113:0` / `114:0,114:0` reproduce the single-run numbers (outputs deleted).
Reasons: MISSION B (second run for any arm whose pre-vs-post comparison carries the claim); two arms on two organs now
point the same way against the working thesis, so a rep2 of each decides whether that is a finding or noise.
After minLesRepair_rep2 (~12:00 Thu) ~17 h remain: the session then decides between a third use (e.g. nothing and
the summary early) from the evidence.
Assumptions: `pancreas_arm.sh <arm>_rep2 114 --same-as minLesRepair` registers fold 1 as for thickSlice_rep2 (generic
branch, not fake-tested this session); disk 2.1 PB free, probabilities ~50 GB fine.
Alternatives considered: no pancreas rep2 (M1 is the declared claim and is marginal: exactly the case for a rep2);
killing posRepair_rep2 to run pancreas first (both fit before the deadline; no gain).
Started: nothing (gpu busy until ~04:00; no cpu work is waiting: the liver rep2 analyses need 113:1's predictions).

### s20 2026-11-25 21:50, event job_finished (pancreas_minLesRepair)
Saw: pancreas_minLesRepair exit 0 after 7.39 h (`$PROJ/logs/pancreas_minLesRepair_20261125_142333.log`; the 2
"error" lines are table text). D114 f0 trained 1000 epochs (best EMA pseudo Dice 0.292), nnU-Net val (43 real) pancreas /
tumour 0.140 / 0.146 (baseline 0.151 / 0.125, thickSlice 0.151 / 0.150); test probs 238 + test_final 238.
**M3 (declared s14) minLesRepair vs baseline, test 238: tumour Dice 0.169 vs 0.177, −0.008 [−0.022, +0.006], p 0.35
(n.s.)**; vs f0 −0.013, vs f1 −0.003 (inside the f1−f0 spread −0.011). Pancreas Dice −0.010 [−0.016, −0.004];
pancreas+tumour −0.027. Lesions: recall 0.429 (baseline 0.550 / 0.521), FP pieces/case 1.29 (16.95 / 5.33), FP ml/case
2.49 (5.21 / 4.19): the arm learnt "small blobs are not tumour", so it predicts far fewer pieces but misses more
lesions. `$nnUNet_results/test_eval_pancreas_minLesRepair/summary.md`.
Decision: gpu `liver_posRepair_rep2` = `liver_arm.sh posRepair_rep2 113 --same-as posRepair` (~6.3 h → ~04:15 Thu);
cpu `B1p_pancreas_prepost_minLes` = `pre_vs_post_pancreas.py --pre 114:0 --workers 12` niced (M1, M2, R1, R2; ~0.5 h).
**Declared now, before posRepair_rep2 has any result:** the s10 comparisons Q1-Q3 are re-run for 113:1 alone and for the
per-case mean of 113:0/113:1 (same baselines); the claim "pre ≠ post for pos" stands only if Q1 on the 2-run mean
has a CI excluding 0 and both runs have the same sign; otherwise Q1 is reported as within run-to-run spread.
Reasons: s19 queue (1). The GPU must not wait for the ~0.5 h M1/M2 analysis; both rep2 runs fit (6.3 + 7.5 h ≪ 31 h),
so the order does not decide whether minLesRepair_rep2 runs; the session that reads M1/M2 decides it (start by ~21:00
Thu at the latest). Q1 is the only pre-vs-post result against the working thesis.
Assumptions: liver_arm.sh posRepair_rep2 works as its header says (same ids as posRepair, fold 1 via make_splits
--same-as); pre_vs_post_liver.py may need a `--pre 113:1` run + a small mean mode (next session, cpu, cheap).
Alternatives considered: minLesRepair_rep2 first (M3 is n.s. and M1/M2 unknown; no reason to prefer it now);
waiting for M1/M2 before using the GPU (idle GPU ~0.5 h for no change in what runs).
Started: see NOTES Log for log paths.

### s19 2026-11-25 19:00, event check
Saw: gpu pancreas_minLesRepair healthy: epoch 929/1000 at 18:59, 17.2 s/epoch, no NaN, 0 error lines, GPU 99 %;
status file ETA train end 19:19, then the 238-case test prediction with probabilities (~2.2 h) → job end ~21:30.
cpu lane idle (no waiting work). Disk 2.1 PB free.
**Correction of s16-s18 time budget:** the deadline is **Fri 27 Nov 05:20** (34.3 h left at 19:00 Wed), not Thu
05:20. s16-s18 planned as if only ~8 h remained after minLesRepair ("last gpu slot", "start by ~21:40 / ~22:50").
In fact ~32 h of GPU remain after ~21:30 → room for ~4 more runs. Revised gpu queue for the sessions to come
(after the M1-M3 evaluation of minLesRepair):
(1) **liver `posRepair_rep2 113 --same-as posRepair`** (~6.3 h): Q1 is the only pre-vs-post result against the
thesis and is within run-to-run spread; (2) **pancreas `minLesRepair_rep2 114 --same-as minLesRepair`** (~7.5 h,
with PANCREAS_TEST_PROBS=1 if M2 needs probabilities) if M1/M2 carry a claim (MISSION B second runs); order (1)/(2)
may be swapped if M1-M3 make pancreas the stronger claim; (3) afterwards decide from the evidence (e.g. a pre arm
for another confirmed rule, or nothing and the summary early). Every run must finish before Fri 05:20 (final
session starts 04:20).
Decision: nothing new; the job end (~21:30) wakes the next session.
Reasons: MISSION "Every session" 3 (healthy → let the job end wake you).
Assumptions: the prediction pass takes ~2.2 h as in G2/arm timings.
Alternatives considered: a cpu job now (nothing declared is waiting; inventing analyses without a question is not
useful).
Started: nothing.

### s18 2026-11-25 15:00, event job_finished (B1_liver_prepost_pos)
Saw: B1_liver_prepost_pos exit 0 after 0.47 h (`$PROJ/logs/B1_liver_prepost_pos_20261125_142334.log`, 0 error lines;
`reports/data/post_rules/liver_test_pre_vs_post_pos/summary.md`). Declared s10 comparisons, liver test 111:
**Q1 posRepair saved 0.291 vs baseline+pos 0.315: −0.024 [−0.039, −0.010] p 1e-4 → not equivalent, post better**;
Q2 posRepair+pos vs baseline+pos −0.014 [−0.027, −0.002] p 0.008; Q3 vs baseline −0.011 [−0.024, +0.001] p 0.059;
R1 vs baseline+ccPost −0.090; R2 with ccPost on both −0.003 [−0.018, +0.011] (equivalent). Liver Dice −0.025 (Q1).
Meaning: for the weak pos rule (84 labels), repairing the training labels does not replace applying it to the
predictions (unlike tumTouch/ccPost, where pre ≈ post). Caveat: one run, and the two ccAucRepair runs differed by
0.022, so Q1's gap is within run-to-run spread → if anything carries a claim against the thesis, it is this, and it
needs posRepair_rep2.
gpu: pancreas_minLesRepair healthy (epoch ~90 at 14:52, 17.3 s/epoch, EMA pseudo Dice 0.26, no NaN; train ETA 19:12,
then the 238-case test prediction with probabilities ~2.2 h → ~21:30).
Decision: cpu: nothing (no waiting cpu work). gpu: unchanged. **Last gpu slot (decided by the session minLesRepair's end
wakes):** (a) if M1/M2 carry a claim and a pancreas rep2 can still finish (5.3 h train + 2.2 h predict before 05:20,
i.e. start by ~21:40): `minLesRepair_rep2 114 --same-as minLesRepair` (without PANCREAS_TEST_PROBS unless M2 needs it);
(b) otherwise **`liver_arm.sh posRepair_rep2 113 --same-as posRepair`** (5.3 h + ~1 h predict, fits if started by
~22:50), then `pre_vs_post_liver.py --rule pos` on the 2-run mean if the script supports it (else per run).
Pancreas rep2 will most likely not fit (minLesRepair ends ~21:30), so (b) is the expected choice.
Reasons: MISSION B ("a second run for any arm whose pre-vs-post comparison carries the claim"); Q1 is the only
pre-vs-post result so far that disagrees with the working thesis, and one run cannot separate it from noise.
Assumptions: liver test prediction ~1 h (D113 took ~1 h in s17); the posRepair_rep2 entry in liver_arm.sh works as
its header comment says (not fake-tested this session).
Alternatives considered: starting nothing on gpu after minLesRepair and writing the summary early (wastes ~7 GPU h
that can settle Q1); a pos repair on pancreas (pos changes 5 labels: generator obeys, no arm).
Started: nothing (gpu busy; cpu has no waiting work). Wake-up set for 19:00 as a health check of the training.

### s17 2026-11-25 14:25, event job_finished (liver_posRepair)
Saw: liver_posRepair exit 0 after 7.02 h (`$PROJ/logs/liver_posRepair_20261125_072131.log`; the 3 "error" lines are
table text). D113 f0 trained 1000 epochs (EMA pseudo Dice 0.748), nnU-Net val (20 real) liver / tumour 0.853 / 0.283.
**Test 111 vs baseline (mean of 101:0/101:1): tumour Dice 0.291 vs 0.303, −0.011 [−0.024, +0.001], Wilcoxon p 0.060
(n.s.)**; vs f0 −0.009, vs f1 −0.013; liver Dice −0.009 [−0.016, −0.003]; FP tumour pieces/case +4.6 (61 vs 67/46);
lesion recall 0.443 (= rep2, f0 0.422). → repairing the 84 labels that violate the position rule does not help (as
expected: pos on the predictions was only +0.013 on test).
Decision: cpu `B1_liver_prepost_pos` = `pre_vs_post_liver.py --rule pos --workers 12` (declared s10 comparisons
Q1-Q3, ~15 min, niced). gpu `pancreas_minLesRepair` = `PANCREAS_TEST_PROBS=1 pancreas_arm.sh minLesRepair 114
--all-synth` (~7.5 h → ~22:00; M1-M3 declared s14).
Reasons: s14-s16 plan; MISSION B (minLes changes 131 ≥ 50 labels; finished arms are evaluated with declared
comparisons). Running the liver pre-vs-post on cpu now keeps both lanes busy.
Assumptions: the last gpu slot (second run) must start by ~22:30 to finish before 05:20 (5.3 h train + ~2 h predict);
minLesRepair should end ~22:00, so it is tight; decided by the session it wakes.
Alternatives considered: posRepair_rep2 first (posRepair alone is n.s. and worse than baseline; its pre-vs-post result
is not in yet, and pancreas is the contrast case with a new arm).
Started: see NOTES Log for log paths.

### s16 2026-11-25 08:55, event job_finished (B2p_build_D114)
Saw: B2p exit 0 after 0.51 h (`$PROJ/logs/B2p_build_D114_20261125_081111.log`, 0 error lines): Dataset114
PancreasSynthRepairMinLes built, 131/999 labels changed (counts match label_rule_counts), tumour voxels 9685523 →
9598260 (−0.90 %), pancreas voxels removed 0, 131 tumour-free; plans copied from D102; preprocessed 1042/1042 pkl.
gpu: liver_posRepair healthy (epoch 265 at 08:40, 17.3 s/epoch, EMA pseudo Dice 0.71, no NaN; train ETA 12:12,
then test prediction ~1 h).
Decision: no new job (gpu busy, cpu has no waiting work). Prepared code for the next two evaluations:
(1) `predict_test.py predict --probs` + `PANCREAS_TEST_PROBS=1` in `pancreas_arm.sh`: the arm's test prediction
saves probabilities in the same pass (fold_X/test_probs/) and copies the segmentations into test_final/, so M2
(grow0.1+minLes needs probabilities) costs no extra ~2 h GPU prediction. Default behaviour unchanged.
(2) `pre_vs_post_liver.py --rule pos` (posRepair, D113 f0: Q1-Q3 = the s10 declarations, + ccPost references);
the tumTouch default re-run reproduces the committed summary byte-identically.
(3) new `nnunet/pre_vs_post_pancreas.py --pre 114:<f>` (M1-M3 as declared in s14, + references minLes / thr0.1+minLes
marked "not declared"; reuses post_rules_test.py's frozen measure and the A3b baseline caches).
**Next gpu (the session woken by posRepair's end):** cpu `pre_vs_post_liver.py --rule pos --workers 12` (posRepair
eval, ~15 min); gpu `ap start --lane gpu pancreas_minLesRepair 'PANCREAS_TEST_PROBS=1 bash "$REPO/nnunet/pancreas_arm.sh"
minLesRepair 114 --all-synth'` (~7.5 h → ~21:00). Then `pre_vs_post_pancreas.py --pre 114:0` (fold from arms.json).
With ~8 h left after that, the last gpu slot fits one more arm only if started by ~21:30 (train 5.3 h + predict
2 h): candidate = minLesRepair_rep2 (`--same-as minLesRepair`) if M1/M2 carry a claim, else posRepair_rep2 if Q1
carries one, else nothing (write the summary early).
Reasons: MISSION B (declared comparisons, finished arms are evaluation); saving a GPU pass makes a second run fit
before the deadline.
Assumptions: nnUNetv2_predict with --save_probabilities writes the same segmentation as without (G2 vs test_final
argmax agreement 1.0000 over 476 cases, s14); post_rules_test.measure asserts agreement > 0.995 anyway.
Alternatives considered: building a minLes reject dataset now as fallback (not needed unless M1 says the repair
hurts; builds in ~0.5 h then); a separate predict_test_probs.sh run after the arm (~2 h GPU more).
Fake test: predict --probs with a stubbed nnUNetv2_predict (2 cases: probs + copies, resume, default path unchanged);
pre_vs_post_liver --rule pos with ARMS patched to 103:0 on 3 cases; pre_vs_post_pancreas --pre 102:0 --arm all on
238 (caches) and --no-probs on 2 cases. Subset outputs deleted.
Started: nothing (gpu busy until ~13:15; cpu: no waiting work).

### s15 2026-11-25 08:30, event job_finished (B0p_pancreas_label_counts)
Saw: B0p exit 0 after 0.24 h (`$PROJ/logs/B0p_pancreas_label_counts_20261125_075415.log`; spine found 999/999).
On the 999 synthetic D102 labels: **minLes changes 131 volumes** (87263 tumour voxels = 0.90 %, 131 pieces; median
536 changed voxels), pos 5 ("generator obeys"), pos+minLes = minLes (131), ccPost reference 88. Every one of the 131
has a single tumour < 1.19 ml, so the repair makes them **tumour-free** (tumour-free volumes 0 → 131).
`reports/data/post_rules/pancreas_label_counts/`. gpu: liver_posRepair healthy (epoch ~150, 17.3 s/epoch, EMA pseudo
Dice ~0.70, train ETA 12:11, then test prediction ~1 h → ~13:30).
Decision: cpu: build **Dataset114_PancreasSynthRepairMinLes** (`build_rule_repair_dataset.py --rule minLes`, extended
this session: target-aware, plans from D102; `build_repair_dataset.copy_plans` got optional src args, liver default
unchanged) + `nnUNetv2_preprocess -d 114` (~1-1.5 h). gpu: when posRepair ends, the session it wakes starts
`pancreas_arm.sh minLesRepair 114 --all-synth` (~7.5 h) and evaluates posRepair (s10 declarations). minLesRepair
comparisons M1-M3 as declared in s14 (unchanged).
Reasons: MISSION B: minLes is the label-definable part of the confirmed F2 and changes >= 50 volumes → one repair arm.
pos (5) → "the generator obeys pos" on pancreas (a recorded answer, no arm).
Assumptions: relabelling a small *drawn* tumour as background leaves the image showing a lesion labelled background
(the same image/label conflict as ccRepair's removed tumour pieces on liver); MISSION says repair, not reject, when a
repair is definable, so repair. A reject arm (drop the 131) would avoid that conflict: an option if M1 says the
repair hurts. Preprocessing 1042 cases niced next to the liver training does not slow it much.
Alternatives considered: reject arm (MISSION: repair first); waiting with the build until the GPU is free (lane idle).
Fake test: pancreas_0000/0005/0007 → 2 changed (both become tumour-free), counts match B0p, uint8, same affine; liver
`--rule pos` on liver_0000/0014 → labels byte-identical to D113.
Started: cpu `B2p_build_D114` (log path in the NOTES Log; ~1-1.5 h).

### s14 2026-11-25 07:55, event job_finished (A3b_frozen_full)
Saw: A3b exit 0 after 0.5 h (`$PROJ/logs/A3b_frozen_full_20261125_072131.log`; argmax agreement probs vs test_final
1.0000 over 476). **Pancreas test 238, frozen s6 set (Holm over 4, 2-run mean vs saved, none 0.183 / 0.172):**
- F1 pos+minLes NOT confirmed (as s7): +0.007 [+0.002, +0.012] (f1 +0.002).
- **F2 grow0.1+minLes CONFIRMED** +0.022 / +0.018, mean +0.020 [+0.013, +0.028], Holm 1e-10; pancreas Dice +0.050.
- **F3 grow0.1+tumNear10 CONFIRMED** +0.023 / +0.017, mean +0.020 [+0.013, +0.027], Holm 1e-9; pancreas +0.050.
- **F4 grow0.1+pos+minLes CONFIRMED** +0.023 / +0.019, mean +0.021 [+0.014, +0.030], Holm 2e-11; pancreas +0.050.
- But the anatomical part of grow does nothing (declared contrast, expectation "grow ≈ thr" written before test held):
  grow0.1+X − thr0.1+X tumour +0.000 / −0.001 / +0.000, pancreas Dice −0.002 (the plain threshold is slightly
  *better* for the gland); thr0.1+minLes +0.019, thr0.1+tumNear10 +0.021, thr0.1+pos+minLes +0.021. Components alone:
  thr0.1 +0.004 (n.s.), grow0.1 +0.005 (n.s.), minLes +0.006, tumNear10 +0.011 (f1 +0.003), pos +0.004; open1 +0.005
  (pancreas −0.010); random matched removal −0.14. Lesion recall 0.55 → 0.53 / 0.52 → 0.51 (F2/F4).
Meaning: on pancreas the gain is a **calibration fix** (lower the decision threshold to 0.1: gland +0.05, the main
failure is under-segmentation) **plus removing small / far tumour pieces** (which the lower threshold creates more of:
together +0.02, each alone ≤ +0.006). Anatomical limits on the growth (distance, HU window, connectivity to the gland)
add nothing over the threshold. The position prior adds ~0.001. So on pancreas, unlike liver, the confirmed effect is
not anatomy-specific: the anatomical rule (minLes = "smaller than any real lesion", a size fact) only works together
with a generic threshold change; a matched random removal is still strongly harmful (which pieces matter).
Decision: cpu: B-prep for the label-definable parts of the confirmed rules: `label_rule_counts.py --target pancreas`
(extended this session; minLes, pos, pos+minLes, ccPost reference on the 999 D102 synthetic labels). grow / thr act
on probabilities and have no label twin (a twin would be a loss re-weighting = custom trainer, excluded by MISSION).
gpu: unchanged (liver_posRepair, train ETA 12:10, then test prediction; ~14:30). Next gpu job is decided by the
session that sees the counts: if minLes changes >= 50 synthetic labels → pancreas minLesRepair arm (the twin of F2's
label part; declared comparisons below); else "generator obeys minLes" and the GPU goes to a posRepair second run
only if its pre-vs-post comparison carries a claim, otherwise to the best remaining option recorded then.
**Declared now (before any count or arm), if a pancreas minLesRepair arm is trained** (238 test, baseline = per-case
mean 102:0/102:1): M1 arm saved vs baseline+minLes (equivalence ±0.02), M2 arm+grow0.1+minLes vs baseline+grow0.1+minLes
(= F2), M3 arm vs baseline; pancreas Dice reported.
Reasons: MISSION B ("apply the rule to the 999 labels, < 50 changed → no arm"); counting selects nothing. Expectation:
MAISI pancreas tumours are single blobs (cc flagged only 88/999), so minLes likely changes few labels.
Assumptions: the val_label_params / pos_bins of the A2 screen (43 real val labels) are the frozen test-time prior and
size cut; D102 synthetic labels use 0/1/2 like the predictions; spine finder works on the synthetic pancreas images
(3/3 in the fake test).
Alternatives considered: training a "thr0.1 twin" (no label twin exists); a reject arm for minLes (repair definable).
Fake test: pancreas_0000-0002 → runs, 0 changed by any rule, spine found 3/3; liver code path unchanged (RULES for
liver identical, same function calls).
Started: cpu `B0p_pancreas_label_counts` (log path in the NOTES Log; ~15-20 min).

### s13 2026-11-25 07:25, event job_finished (G2_testprobs_102)
Saw: G2 exit 0 after 4.12 h (`$PROJ/logs/G2_testprobs_102_20261125_031312.log`, 0 error lines): fold 0 238/238 and
fold 1 238/238 probability files in `fold_X/test_probs/`. Disk 2.1 PB free.
Decision: cpu: `A3b_frozen_full` = `post_rules_test.py --split test --workers 12` (all frozen F1-F4 + controls, Holm
over the 4, as frozen in s6; nice -n 10 next to training). gpu: `liver_arm.sh posRepair 113 --all-synth` (D113, s10
declarations: posRepair saved vs baseline+pos (equivalence ±0.02), posRepair+pos vs baseline+pos, posRepair vs
baseline; liver Dice reported). Both start now.
Reasons: s6/s12 plan; F2-F4 need exactly these probabilities; the GPU would idle otherwise. A pancreas B arm can only
follow a confirmed rule; F2-F4 all contain grow (needs probabilities, no label twin), so even a confirmation would
not give a pancreas pre arm directly → posRepair does not block anything more useful.
Assumptions: post_rules_test.py asserts probs vs test_final argmax agreement (> 0.995) itself; running it with
12 workers niced next to the liver training slows training little.
Alternatives considered: pancreas thr0.1-label arm (no confirmed rule yet); thickSlice_rep2 (bar not met, s12).
Started: cpu `A3b_frozen_full`, gpu `liver_posRepair` (log paths in the NOTES Log; ~1-2 h / ~7 h).

### s12 2026-11-25 03:15, event job_finished (pancreas_thickSlice)
Saw: G1 thickSlice exit 0 after 7.38 h (`$PROJ/logs/pancreas_thickSlice_20261124_194809.log`; the 2 "error" lines
are table text). nnU-Net val (43 real, pancreas / tumour): 0.151 / 0.150 (baseline mean Validation Dice 0.151 / 0.125
for f0 / f1). **Test 238 (D112 f0 vs baseline mean of 102:0/102:1): tumour Dice 0.161 vs 0.177, −0.016 [−0.030,
−0.002], Wilcoxon/Holm p 0.023 (median diff 0) → worse, not a win**; vs f0 −0.021, vs f1 −0.011 (n.s.); noise pair
f1 − f0 −0.011. Pancreas Dice +0.000 [−0.007, +0.008]; FP tumour pieces/case 8.4 (vs 17.0 / 5.3), lesion recall
0.504 (vs 0.550 / 0.521). Subgroups (exploratory, in-session, `test_cases.csv`): slices >= 4 mm (n 40) pancreas
+0.030, tumour −0.002; < 4 mm (198) pancreas −0.006, tumour −0.019; fat around the gland (hu_shell < 0, n 62)
pancreas −0.003, tumour −0.026. → re-slicing the synthetic images to real slice thicknesses helps the gland a little
on thick-slice scans only and costs tumour Dice on thin ones; it does not close the image gap (fat untouched, as
expected: the re-slicing does not add fat).
Second thickSlice run: no (val score mean of pancreas + tumour 0.151 vs baseline ~0.138: +0.013 < the 0.02 bar;
by the EMA pseudo Dice 0.286 vs 0.300 / 0.294 it is lower).
Decision: gpu: `predict_test_probs.sh 102 0 1` (s6 plan; F2-F4 need test probabilities; ~4.4 h). cpu: nothing (no
analysis waits; the full frozen test run needs the probs). Next: when the probs are done, cpu `post_rules_test.py`
full test run (F1-F4, Holm over 4); gpu right after: `liver_arm.sh posRepair 113 --all-synth` (s10/s11), unless
F2-F4 confirm a pancreas rule with a B twin first (grow needs probabilities: no label twin; so posRepair likely next).
Reasons: MISSION A3 / s6 freeze; the GPU would idle otherwise.
Assumptions: disk fine (2.1 PB free); probs reproduce test_final argmax (asserted later by post_rules_test.py).
Alternatives considered: posRepair first (rejected in s11: pancreas F2-F4 were frozen first; order kept);
thickSlice_rep2 (bar not met).
Started: gpu `G2_testprobs_102` (log path in the NOTES Log; expected end ~07:45).

### s11 2026-11-24 23:55, event job_finished (B1_liver_prepost_D113)
Saw: B1 exit 0 after 1.04 h (`$PROJ/logs/B1_liver_prepost_D113_20261124_224625.log`). Declared comparisons (s10),
liver test 111: P1 ccRepair saved 0.375 vs baseline+tumTouch 0.365 +0.009 [−0.002, +0.021] p 0.14 (not within ±0.02,
by 0.001); P2 +0.012 [+0.000, +0.023]; P3 vs baseline +0.072; R1 ccRepair vs baseline+ccPost −0.006 [−0.017, +0.003]
**equivalent**, R2 (ccPost on both) −0.001 equivalent. ccRepair liver Dice −0.007 vs baseline. → pre ≈ post for the
one-organ / tumour-in-organ rule (strongest evidence yet for the working thesis; tumTouch alone is slightly weaker
than the training-time repair, the full cc rule matches it). D113 LiverSynthRepairPos built: 84 changed (= B0),
tumour voxels −0.35 %, 14 tumour-free (was 3); preprocessed 1019/1019.
gpu: thickSlice healthy (epoch 812, 17.2 s/epoch, EMA pseudo Dice 0.286, train ETA 00:43, then its test prediction
~03:00).
Decision: wrote `nnunet/liver_arm.sh` (the liver twin of `pancreas_arm.sh`: 20 val / 111 test / baseline 101:0+101:1,
dataset must be preprocessed; `pancreas_arm.sh` untouched because it is being executed). GPU queue unchanged:
thickSlice (→ ~03:00) → `predict_test_probs.sh 102 0 1` (F2-F4, ~4.4 h) → `liver_arm.sh posRepair 113 --all-synth`
(~6-7 h), unless a pancreas B arm is confirmed by F2-F4 first. cpu: nothing to start now (no analysis waits: thickSlice
eval needs its test predictions; F2-F4 need test probs).
Reasons: MISSION B / s10 declarations; no queue in `ap`, so the next gpu job starts when thickSlice's end wakes a
session.
Assumptions: the steps 2-5 of liver_arm.sh work as in pancreas_arm.sh (same code with liver constants; make_splits
--list on D113 and the missing-dataset error checked; train/predict not run here).
Alternatives considered: posRepair before the pancreas test probs (rejected: pancreas is the contrast case and F2-F4
were frozen first); idle cpu work (report 4 checkpoint_best is VM work).
Started: nothing (both lanes: gpu busy, cpu has no waiting work).

### s10 2026-11-24 22:55, event job_finished (B0_liver_label_counts)
Saw: B0 exit 0 after 0.22 h (`$PROJ/logs/B0_liver_label_counts_20261124_222754.log`; spine centre found 999/999).
On the 999 synthetic D101 labels: **tumTouch changes 598 volumes** (all lose tumour; 1659281 tumour voxels = 4.64 %,
1701 pieces), **pos changes 84** (79 lose tumour; 124429 voxels = 0.35 %, 123 pieces; median 223 changed voxels),
ccPost (reference) 656 (598 lose tumour, 1659548 voxels, 1704 pieces). `reports/data/post_rules/liver_label_counts/`.
Both are >= 50 → "arm possible" by MISSION B. But tumTouch's label twin = ccRepair's tumour part (same 598 volumes,
tumour voxels differ by 267 of 1.66 M); ccRepair (D103 f0) only adds the 58 liver-only volumes. The generator
violates tumour-in-organ often (60 % of volumes), and the twin of that rule is already trained.
gpu: thickSlice healthy (epoch 573 at 22:38, 17.2 s/epoch, EMA pseudo Dice 0.279, no NaN; train ETA 00:40, then its
test prediction, ~03:00).
Decision: cpu: one chained job `B1_liver_prepost_D113`: (1) new `nnunet/pre_vs_post_liver.py`: frozen A3L variants on
ccRepair's test predictions + the declared comparisons below (finished arm: evaluation, not selection); (2) new
`nnunet/build_rule_repair_dataset.py --rule pos` → **Dataset113_LiverSynthRepairPos** (999 labels, pos repair, plans
copied from D101; the build asserts it changes exactly B0's per-volume counts), then `nnUNetv2_preprocess -d 113`.
No tumTouch arm (D106 "touch" in build_repair_dataset.py would be its twin): ccRepair is it.
gpu: unchanged. After thickSlice: `predict_test_probs.sh 102 0 1` (pancreas F2-F4) as planned; then the liver posRepair
arm (D113, one run; needs a liver runner like pancreas_arm.sh — next session writes `nnunet/liver_arm.sh`), unless a
pancreas B arm is confirmed first (pancreas has priority: the contrast case).
**Declared before reading (tumTouch pre vs post, LiTS test 111, baseline = per-case mean 101:0/101:1):** P1 ccRepair
saved vs baseline+tumTouch (equivalent if 95 % CI within ±0.02), P2 ccRepair+tumTouch vs baseline+tumTouch, P3
ccRepair vs baseline; references R1/R2 = P1/P2 with ccPost. **posRepair (D113) comparisons, declared now:** posRepair
saved vs baseline+pos (equivalence ±0.02), posRepair+pos vs baseline+pos, posRepair vs baseline; liver Dice reported.
Reasons: MISSION B (rule changes >= 50 → twin); training a tumTouch twin would duplicate ccRepair (8 GPU h for a known
answer). pos changes few labels and little tumour, so the arm is a weak but cheap test of the corollary "a rule changes
something only where it is violated" (expected: posRepair ≈ baseline, while pos post-hoc +0.013); the GPU is free
after ~07:30 Wed otherwise.
Assumptions: ccRepair's extra liver-only removals (58 vols) do not matter for the tumour comparison; the val-label pos
prior (union of 20) is the right prior for synthetic labels too; liver preprocessing with 12 procs takes ~1 h.
Alternatives considered: tumTouch arm D106 (rejected: near-duplicate of ccRepair); no pos arm (rejected: GPU would
idle, MISSION B says train when >= 50); a reject arm for pos (repair is definable, so no).
Fake test: build on liver_0000/0014/0023 → 2 changed, counts match B0 (liver_0014 becomes tumour-free: its whole 9768-
voxel tumour lies outside the prior), uint8, same affine; pre_vs_post on lits_000/001 runs.
Started: cpu `B1_liver_prepost_D113` (log path in the NOTES Log; ~1.5-2 h).

### s9 2026-11-24 22:30, event job_finished (A3L_liver_test)
Saw: A3L exit 0 after 1.12 h (`$PROJ/logs/A3L_liver_test_20261124_211829.log`; the 6 "error" lines are table rows
with "rand_"/"nan"). Val sanity reproduces the s8 screen exactly. **Liver test (111 x 101:0 / 101:1, none 0.301 / 0.305):**
- **FL1 tumTouch CONFIRMED**: +0.065 / +0.061, mean +0.063 [+0.046, +0.081], Holm 1e-14; liver Dice unchanged; FP
  tumour pieces 67 → 9 / 46 → 8; lesion recall 0.422 → 0.408 / 0.443 → 0.439.
- **FL2 pos CONFIRMED**: +0.011 / +0.014, mean +0.013 [+0.007, +0.019], Holm 8e-16; liver Dice +0.017.
- **FL3 tissueVal NOT confirmed**: mean +0.009 [+0.002, +0.016] (Holm 5e-5, but < the 0.01 floor).
- References/controls: ccPost +0.078 (0.381, as known), ccTol10 +0.070, ccPost+pos = ccPost exactly,
  ccPost+tissueTxt +0.000; tumNear10 +0.056; tissueTxt +0.004; **open1 +0.011 [+0.007, +0.016] ≈ pos** (a generic
  opening does as much as the position prior for tumour Dice; pos also lifts liver Dice, open1 does not);
  rand_tumTouch −0.187, rand_pos −0.035. Contrast tumTouch − ccPost −0.016 [−0.025, −0.008] (f0 −0.014, f1 −0.018):
  the tumour-in-organ rule alone gets ~80 % of the one-organ gain; nothing adds to ccPost on test either.
Meaning for the thesis: on liver, the anatomical rules that help are those against *disconnected false-positive
pieces* (one organ, tumour in organ); a matched random removal of the same number of pieces is strongly harmful, so it
is which pieces are removed (anatomy), not how many. The position prior is real but small and ≈ a generic opening.
gpu: thickSlice healthy (epoch 525 at 22:24, 17.2 s/epoch, EMA pseudo Dice 0.279; train ETA ~00:40, then its test
prediction in the same runner).
Decision: cpu: B-prep for the confirmed rules (MISSION B): new `nnunet/label_rule_counts.py` applies tumTouch and pos
(frozen s8 parameters, test-time prior = union of 20 val labels) + ccPost as reference to the 999 D101 synthetic
labels and counts changed volumes. Next session: if tumTouch or pos changes >= 50 volumes, build a repair dataset
(new id >= 113) on the cpu lane and queue its training after the pancreas test probs; else record "generator obeys".
gpu: unchanged (thickSlice; then `predict_test_probs.sh 102 0 1` for F2-F4).
Reasons: MISSION B ("only for confirmed rules"; < 50 changed → no arm). tumTouch is a new liver rule distinct from cc
(a tumour piece outside the liver is always also outside the main structure, so its label twin is a subset of
ccRepair's changes: expected small-to-moderate count; the count decides).
Assumptions: the spine-centre finder works on synthetic MAISI images (3/3 found in the fake test); the pos prior from
real val labels is the right one for synthetic labels too (it is the frozen test-time prior).
Alternatives considered: a tumTouch pre arm without counting (MISSION requires the count); a liver pre arm for pos
(≈ open1 control, small gain: low priority even if the count allows); waiting for pancreas F2-F4 before any liver B
(independent lanes).
Fake test: liver_0000-0002: runs, 10 s for 3 volumes; tumTouch = ccPost on these 3 (2 changed), pos 0 changed.
Started: cpu `B0_liver_label_counts` (log path in the NOTES Log, ~15-20 min).

### s8 2026-11-24 21:25, event job_finished (A2L_liver_val)
Saw: A2L liver val screen exit 0 after 0.45 h (`$PROJ/logs/A2L_liver_val_20261124_204456.log`; 20 LiTS val x 101:0 /
101:1, 199 real val lesions; the 4 "error" lines were table rows containing "rand_"/"nan"). none 0.289 / 0.297.
Promising (gain > 0 both runs, mean >= 0.01, <= 5 % of 398 lesion-runs lost): ccPost +0.097/+0.113 (lost 4),
ccTol5/10/20 (+0.092-0.107, lost 2/1/0), ccK2/K3 (~ccPost), **tumTouch +0.084/+0.097 (lost 2)**, tumNear10
+0.083/+0.076 (lost 0), **pos +0.027/+0.024 (liver Dice +0.019/+0.025, lost 0)**, **tissueVal (1..210 HU)
+0.018/+0.020 (lost 0)**. Not promising: tissueTxt +0.007/+0.009, minLes no-op (smallest real val lesion 0.0003 ml),
minLes0.5 lost 22, open1 +0.009/+0.006, dilate1 −0.04, random controls −0.06 to −0.25. **ccPost+minLes / +pos /
+tissueTxt = ccPost exactly**: nothing tried adds to the one-organ rule on liver val. (Table header says "pancreas
Dice": it is liver Dice for this target; cosmetic, the data key is liver_dice.)
gpu: thickSlice healthy (epoch 265 at 21:07, 17.2 s/epoch, EMA pseudo Dice 0.279, no NaN; train ETA ~00:40).

**FREEZE liver (A3, before any test run of these rules; nothing below may change after reading test):**
- Frozen rules, Holm over these 3 (per run and for the per-case mean of the 2 runs), main metric per-case tumour Dice
  vs the saved prediction, liver baseline runs 101:0 / 101:1, checkpoint_final, 111 LiTS test cases:
  FL1 `tumTouch` (liver tumours lie in the liver: drop tumour pieces without a 26-neighbour predicted liver voxel),
  FL2 `pos` (spine-relative 2D position prior, union of all 20 real val liver labels, 2 mm bins, 10 mm margin;
  pieces < 50 % inside -> bg), FL3 `tissueVal` (predicted liver/tumour voxels outside 1..210 HU, the p0.5-p99.5 of the
  real val labels -> bg). Code `nnunet/post_rules.py` functions unchanged, wrapper `nnunet/post_rules_test_liver.py`
  VERSION liverfrozen1.
- Reference / controls (reported, not in Holm): ccPost and ccTol10 (one-organ rule; ccPost's test effect is already
  known from the liver study, so they are references, not confirmations), ccPost+pos, ccPost+tissueTxt (does anatomy
  add to ccPost?), tumNear10, tissueTxt, open1, rand_tumTouch, rand_pos (random tumour pieces matched in count).
- Declared secondary contrasts: tumTouch − ccPost (does the tumour-in-organ rule alone reach the one-organ gain?),
  ccPost+pos − ccPost, ccPost+tissueTxt − ccPost (expectation from val: ≈ 0).
- Confirmed on test = Holm p < 0.05 for the 2-run mean, gain > 0 in both runs and mean gain >= 0.01 (as pancreas).
Decision: cpu: `A3L_liver_test` = post_rules_test_liver.py on val (sanity: reproduces the screen) then test (111 x 2).
gpu: nothing new until thickSlice ends (~00:40 train, then its own test prediction); then `predict_test_probs.sh 102 0
1` (s6 plan) for F2-F4. B-prep for liver: if FL1/FL2/FL3 confirm, count how many of the 999 synthetic liver labels the
rule would change (MISSION B: < 50 → no arm).
Reasons: MISSION A3 (<= 4 frozen per organ + controls, one test run). Three distinct anatomical facts not yet tested on
liver test: tumour-in-organ, position, tissue HU. ccTol10 not in the family: a variant of ccPost whose test result is
known (0.381), so it cannot be a clean confirmation; tumNear10 is a near-duplicate of tumTouch.
Assumptions: pos prior on test = union of all 20 val label bin sets (cached `pos_bins.npz`); liver HU window 1..210 from
`liver_val/val_label_params.json`; the test reference is read only after the rules are applied (as pancreas).
Alternatives considered: freezing ccTol10 as FL4 (rejected: known result, near-duplicate); tumNear10 instead of
tumTouch (tumTouch has the larger val gain and the stricter anatomical statement); waiting for the pancreas test
probabilities before any liver test (no reason: independent lane, CPU only).
Fake test: --split val --cases lits_007 reproduces the screen exactly (f0 tumTouch 0.684, pos 0.590, tissueVal 0.607;
f1 0.520 / 0.585 / 0.614).
Started: cpu `A3L_liver_test` (`$PROJ/logs/A3L_liver_test_20261124_211829.log`; val sanity then test, ~0.5-1 h).

### s7 2026-11-24 20:45, event job_finished (A3a_frozen)
Saw: A3a exit 0 after 0.29 h (`$PROJ/logs/A3a_frozen_20261124_201746.log`). Val (43) reproduces the s6 screen exactly
(pos+minLes +0.015/+0.006, grow0.1+tumNear10 +0.014/+0.019; grow0.1+X − thr0.1+X ≈ 0). Test (238, no-prob rules):
**F1 pos+minLes NOT confirmed**: 2-run mean +0.007 [+0.002, +0.012] (p 1.3e-7, but < the 0.01 floor), f0 +0.012,
f1 +0.002 [−0.005, +0.007]; lesion recall 0.55 → 0.46 / 0.52 → 0.44; FP pieces 16.9 → 0.8 / 5.3 → 0.8. Controls:
minLes +0.006 (pos adds ~0.001), pos +0.004, tumNear10 +0.011 (f1 +0.003), open1 +0.005, rand −0.14. (Holm in this run
was over F1 alone; the full run with F2-F4 recomputes Holm over 4, which does not change F1's verdict: gain < 0.01.)
gpu: thickSlice healthy (epoch 147 at 20:32, 17.3 s/epoch, EMA pseudo Dice 0.273, no NaN; train ETA ~00:40, then
test prediction ~2.2 h → ~03:00-05:30).
Decision: cpu: liver A2 val screen (`post_rules.py --target liver`, new: same rules on the 20 LiTS val cases of
101:0 / 101:1, no probs, + ccPost+minLes / ccPost+pos / ccPost+tissueTxt). No B arm / B-prep for F1 (not confirmed;
MISSION B is for confirmed rules only). gpu: nothing new until thickSlice ends; then `predict_test_probs.sh 102 0 1`
for F2-F4 as planned in s6.
Reasons: MISSION plan puts liver A2/A3 on the cpu lane; the pancreas val screen is finished and frozen, and after
reading test any new pancreas rule would be chosen with test knowledge. Liver asks the thesis question directly:
does anatomy beyond the cc rule add to ccPost (the liver's known winner), and do non-cc anatomical rules (pos,
tissue, tumTouch) reach the cc rule's gain alone?
Assumptions: liver val label minLes = 0.0003 ml (LiTS val has 1-voxel lesions) → minLes is a no-op for liver (so
minLes0.5 is a fixed textbook-free size cut: flagged); spine-centre code works on LiTS (all 20 val labels got bins);
the 4 fake-test caches (lits_007/008) are reused by the real run (same VERSION, same code).
Fake test: lits_007 + lits_008: runs; none 0.420/0.412 → ccPost-type rules ~+0.3, pos +0.13, tissueVal +0.11,
rand controls −0.37 (2 cases only, not a result).
Alternatives considered: counting F1's training-label changes anyway (cheap but MISSION ties B-prep to a confirmed
rule; skipped); liver with all 7 runs (the promising criterion is defined on the 2 baseline runs; arms later, for
frozen rules); more pancreas screening (test seen: no).
Started: cpu `A2L_liver_val` (`$PROJ/logs/A2L_liver_val_20261124_204456.log`, ~15-30 min).

### s6 2026-11-24 20:35, event job_finished (A2b_postrules_val)
Saw: A2b second val screen exit 0 after 0.21 h (`$PROJ/logs/A2b_postrules_val_20261124_200057.log`, argmax
agreement 1.0000 over 86). **6 combinations promising**, no single rule: pos+minLes +0.015/+0.006 (lost 4 of 86),
grow0.1+minLes +0.007/+0.018, grow0.1+tumNear10 +0.014/+0.019 (lost 0), grow0.05+minLes +0.004/+0.017,
grow0.1+growT0.2+minLes +0.008/+0.020, grow0.1+pos+minLes +0.009/+0.019. pos alone +0.005/+0.002 (0 lost, FP pieces
17 → 11), minLes1.75 +0.015/+0.008 but lost 5 (> 5 %), growT ±0, d20 = d10. **Control thr0.1 lifts gland Dice
+0.058/+0.049, as much as grow0.1 (+0.053/+0.047)**: the gland gain is a lower threshold, not the anatomical limits.
Ledger filled (rows 10-15, `pancreas_val/summary_screen2.md`). gpu: G1 thickSlice healthy (epoch 78 at 20:11,
17.3 s/epoch, EMA pseudo Dice 0.233, no NaN; train ETA ~00:40, then test prediction ~2.2 h).

**FREEZE (A3, before any test run of these rules; nothing below may change after reading test):**
- Frozen rules, Holm over these 4 (per run and for the per-case mean of the 2 runs), main metric per-case tumour Dice
  vs the saved prediction, both baseline runs 102:0 / 102:1, checkpoint_final, 238 MSD07 test cases:
  F1 `pos+minLes`, F2 `grow0.1+minLes`, F3 `grow0.1+tumNear10`, F4 `grow0.1+pos+minLes`.
- Exact parameters (code `nnunet/post_rules.py` at commit of this entry, wrapper `nnunet/post_rules_test.py`
  VERSION frozen1): minLes 1.19 ml (smallest real val lesion); tumNear 10 mm; grow t 0.1 on p(pancreas)+p(tumour),
  10 mm, 26-connected to the predicted organ, -50..300 HU, label argmax(p1, p2); pos: spine centre from bone > 200 HU
  (40 mm half-width, posterior half of the body, 20 mm z median), prior = union of all 43 real val labels'
  spine-relative 2D occupancy (2 mm bins, 10 mm margin), pieces < 50 % inside → bg.
- Controls / components (reported, not in Holm): minLes, pos, grow0.1, tumNear10, thr0.1, thr0.1+minLes,
  thr0.1+tumNear10, thr0.1+pos+minLes (new: the combos with a plain threshold instead of grow), open1, rand_minLes,
  rand_pos+minLes (random tumour pieces matched in count).
- Declared secondary contrasts: grow0.1+X − thr0.1+X (tumour + pancreas Dice; tests the anatomical part of grow);
  pancreas Dice of every rule. Expectation from val (written before test): grow ≈ thr.
- Confirmed on test = Holm p < 0.05 for the 2-run mean and mean gain > 0 in both runs and gain >= 0.01 (noise
  floor). Only confirmed rules go to B.
Decision: cpu: `A3a_frozen` = post_rules_test.py on val (all frozen + new thr controls; sanity: must reproduce the
screen) then on test with `--no-probs` (F1 + no-prob controls, now). gpu: after thickSlice ends (~05:30), the next
session starts `predict_test_probs.sh 102 0 1` (new; ~4.4 h, ~64 GB; disk 2.1 PB free) for F2-F4, then the full
test run of post_rules_test.py. B-prep (cpu, after A3a): count how many of the 999 synthetic training labels minLes
and pos would change (if F1 confirms; counting itself selects nothing).
Reasons: MISSION A3 (<= 4 frozen, controls, one test evaluation). The 4 chosen are the promising ones that are
distinct: one without probabilities (pos+minLes, has a pre-training twin), the simplest grow combo (minLes), the
best mean (tumNear10), and the full combination; grow0.05+minLes and +growT0.2 are near-duplicates (growT adds
~0.001). No gland-only rule frozen: grow0.1 does not beat thr0.1 on val (my s5 condition not met); grow0.1 and
thr0.1 are still reported as controls with pancreas Dice. The thr0.1+X twins make the grow-vs-threshold question
testable inside the combinations.
Assumptions: pos prior on test from all 43 val labels (no test information; on val it stays leave-one-out). Probs
on test reproduce the saved test_final label maps (asserted > 0.995 argmax agreement per case; the same
checkpoint and nnU-Net settings). GPU after thickSlice: test probs before any B arm, because B needs a confirmed
rule and F1 may already confirm from the CPU run tonight; if F1 confirms and changes >= 50 training labels, its B
arm could go first instead (decided by the session that sees both).
Alternatives considered: interrupting thickSlice for test probs (no: it is half-way, and G1 is the image-gap
question); freezing grow0.05+minLes (near-duplicate); minLes1.75 (lost > 5 %); Holm over 8 incl. per-run (the
2-run mean is the primary, per-run reported).
Fake test: post_rules_test.py --split val on msd_006 + msd_025: per-case values identical to the screen (e.g.
msd_006 f0 pos+minLes 0.3823, grow0.1+tumNear10 0.3673).
Started: cpu `A3a_frozen` (log in the NOTES Log), expected ~20-30 min.

### s5 2026-11-24 20:00, event job_finished (A2_postrules_val)
Saw: A2 first screen exit 0 after 0.3 h (`$PROJ/logs/A2_postrules_val_20261124_193604.log`; 86 run/case pairs, prob
argmax agreement 1.0000). **No rule promising** (gain > 0 in both runs, mean >= 0.01, <= 5 % lesions lost). Val
tumour Dice none 0.141 / 0.133 (pancreas 0.162 / 0.118). FP-removal rules help f0 (17 FP pieces/case) and hurt f1
(6/case): ccK2 +0.018/−0.020, tumTouch +0.017/−0.006, tumNear10 +0.016/−0.007 (lost 3); minLes +0.013/+0.005
(lost 4 of 86: near miss, but the open1 control does +0.009/+0.001); tissue rules ±0.001; ccTol* hurt f1 like ccPost.
Grow: gland Dice +0.021/+0.018 (t 0.3) → +0.053/+0.047 (t 0.1), tumour ±0.01; but dilate1 (no probabilities) gives
the gland +0.047/+0.040 too (and tumour −0.035/−0.018). Random removal controls −0.08 to −0.14 (in few-piece cases
the pieces removed are the hits). Numbers `reports/data/post_rules/pancreas_val/summary_screen1.md`, ledger updated.
gpu: G1 thickSlice healthy (epoch ~16 at 19:53, 17.3 s/epoch, EMA pseudo Dice rising; ETA train ~00:40 Wed).
Decision: cpu: second val screen (`post_rules.py` VERSION postrules2, all first-screen rules recomputed + new):
lower grow thresholds (0.05 / 0.02) and a 20 mm window; growT (tumour growth on p(tumour) 0.2 / 0.1); minLes
sensitivity (0.5 ml, 1.75 ml = p5 of val lesions); `pos` (spine-relative 2D position prior from the other 42 val
labels, leave-one-out; spine centre per slice from bone HU only); combinations (grow + minLes / tumNear10 / growT /
pos); controls thr0.1 / thr0.05 (the same threshold without anatomy: tests whether grow is just a lower threshold),
rand_minLes / rand_pos. gpu: nothing new (G1 running; s4's wake-up at 21:18 checks it).
Reasons: the first screen says the two failure modes need different rules: under-segmentation (grow; the question is
whether the anatomical limits beat plain thresholding / dilation, hence thr controls) and FP pieces in f0 vs lost
lesions in f1 (combine growth, which reconnects lesions to the gland, with tolerant tumour rules; a position prior
that removes FPs by location rather than by connectivity). Fake test on msd_006 + msd_025: runs, ~1 min per case;
pos centre sane (msd_006 gland 52-109 mm anterior of the spine centre, tail to the left; HU 106 at the centre).
Assumptions: the LOO prior keeps the val-label parameter out of the case it scores (the 42 others still overlap the
scored set across cases: in-sample at the set level, flagged; test confirms). The promising criterion stays as
written (tumour Dice); a rule that helps only the gland (grow) is recorded as a gland finding, not promoted on
tumour Dice: for A3 I will also freeze the best gland rule if it beats its thr/dilate controls, because the MISSION
says pancreas Dice must be reported and under-segmentation is the main failure.
Alternatives considered: z-position (vertebral level) prior: needs vertebra labelling, postponed; liver A2: lower
priority, after pancreas; freezing now (first screen has no winner, nothing to freeze).
Started: cpu `A2b_postrules_val` (log in the NOTES Log), expected ~25-30 min. Its end wakes the next session: fill
the ledger, then A3 freeze (<= 4 rules + controls) and the test run.

### s4 2026-11-24 19:50, event job_finished (G0_valprobs)
Saw: G0 exit 0 after 0.8 h (`$PROJ/logs/G0_valprobs_20261124_185954.log`): fold 0 and fold 1 each 43/43 val
probability files. A2_postrules_val (cpu) started its real run right after (it polled for "fold 1: 43 / 43"),
still running at 19:50 (the files in `reports/data/post_rules/pancreas_val/` dated 19:35 are from s3's fake test and
will be overwritten by the run).
Decision: gpu: start G1 `pancreas_arm.sh thickSlice` (D112 built + preprocessed in s3; the runner skips build and
preprocessing, registers the fold, trains 1000 epochs, predicts 238 test, evals vs baseline). Wake-up +90 min to
check the training is healthy. cpu: A2 keeps running; its end wakes the next session (ledger + second screen).
Reasons: MISSION plan (G1 after G0); the GPU would idle otherwise; independent of the filter question.
Assumptions: the runner's build step only re-checks existing files (build_thick_dataset.py skips existing outputs,
plans exist) so it costs minutes of CPU next to A2 (376 cores, 2 TB RAM: no contention worth avoiding).
Alternatives considered: none (planned, no free choices).
Started: gpu `pancreas_thickSlice` (log path in the NOTES Log), expected end ~05:30 Wed (5.3 h train + 2.2 h test).

### s3 2026-11-24 19:40, event job_finished (D112_build)
Saw: D112_build exit 0 (`$PROJ/logs/D112_build_20261124_190840.log`): 999 thick volumes (1.25 mm 29, 2.5 mm 823,
3 mm 19, 5 mm 101, 7.5 mm 27) + 43 real val linked; preprocessing 1042/1042 (3126 files, same count as D102).
G0 fold 0 probabilities 43/43 done (19:26), fold 1 at ~20/43 at 19:36 (ends ~19:50).
Decision: gpu: nothing new (G0 still running; one GPU process at a time); the session woken by G0's end starts G1
`pancreas_arm.sh thickSlice` (build + preprocess are done, the runner should skip them). cpu: A2 first screen,
`nnunet/post_rules.py` (new): 17 rules + 5 controls on the 43 val predictions of both runs (definitions in its
docstring, ledger `reports/data/post_rules/ledger.md`); the job waits for G0's fold-1 probabilities (polls the G0
log, max 1 h, then falls back to `--no-probs`).
Reasons: MISSION A2; A1 showed the plain one-organ rule removes real lesions in fragmented glands, so the first
screen covers tolerant one-organ variants (distance, k pieces), tumour-belongs-to-gland, tissue HU, size, and grow
rules (the only kind that can fix under-segmentation), each with a non-anatomical control (random removal matched to
ccPost / ccTol10 / tumTouch, opening, plain dilation as growth without probabilities).
Assumptions: val-label parameters (HU window [-95, 213] = p0.5/p99.5 of val pancreas ∪ tumour; smallest val lesion
1.19 ml) are allowed by MISSION ("real val labels") although the same cases score the rule: in-sample, flagged in
the ledger; test confirms. Probabilities: npz (C, z, y, x) transposed to the NIfTI order; argmax agrees with the
saved label map (1.0000 on msd_006; the script asserts > 0.995 per case).
Fake test: msd_006 f0: ccPost 0.341 → 0.382 (as s1); grow0.1 pancreas Dice 0.076 → 0.124; dilate1 0.165 (!: plain
dilation lifts gland Dice too: under-segmentation; the control matters); ~1 min per case.
Alternatives considered: position prior (spine landmark) postponed to the second screen (more code; first see whether
the simple rules help at all); liver A2 later (lower priority).
Started: cpu `A2_postrules_val`, log `$PROJ/logs/A2_postrules_val_20261124_193604.log`, expected end ~20:05.
Next: G0 end → start G1 thickSlice (gpu) + `ap wake-at '+90 minutes'`; A2 end → fill the ledger, choose the second
screen (combinations of the promising ones, position prior, grow thresholds); pancreas Dice counts too.

### s2 2026-11-24 19:15, event job_finished (A1)
Saw: A1 exit 0 (log `$PROJ/logs/A1_pancreas_aucpost_20261124_190320.log`; the 3 "error-looking" lines are table
text, no traceback). Outputs `reports/data/test_eval_pancreas/auc_post{,_val}/` (summary, per_case, components).
**Pancreas ccPost hurts, unlike liver.** Test (238), tumour Dice none → ccPost: f0 0.183 → 0.163 (none − ccPost
+0.020 [+0.000, +0.041]), f1 0.172 → 0.139 (+0.033 [+0.014, +0.052]); pancreas Dice 0.209 → 0.189 / 0.173 → 0.157;
lesion recall 0.550 → 0.354 / 0.521 → 0.304; FP pieces/case 16.9 → 0.7 / 5.3 → 0.5. ccAucPost0.509 vs ccPost:
−0.001 / −0.002 (baseline −0.001 [−0.004, +0.001], p 0.4): adds nothing. Val (43): none → ccPost f0 0.141 → 0.145,
f1 0.133 → 0.087 (lesion recall 0.465 → 0.349 / 0.233); stricter cuts (val-only sweep) all worse: 0.55 −0.002/−0.003,
0.6 −0.033/−0.030, 0.7 −0.050/−0.053; sep AUROC (FP lower) 0.75 / 0.58.
Reading: the cc rule removes FP pieces (17 → <1 per case) but also ~1/3 of the real lesions, because the predicted
gland is fragmented (under-segmentation): tumours sitting in gland parts the model missed are not connected to the
largest predicted pancreas piece. Consistent with the corollary: the rule acts where predictions violate it, but here
the violation is mostly the model's *missing* gland, not anatomically wrong tumours. Points A2 to rules with
tolerance (tumour near / adjacent to the gland, distance-based keep) and to grow rules (G0 probabilities).
Decision: cpu lane: build + preprocess D112 (thickSlice) now (`build_thick_dataset.py --workers 16 --plans` +
`nnUNetv2_preprocess -d 112 -np 16`), so G1 training can start right after G0 (~20:00). gpu lane: G0 still running
(predicting, ~25 % at 19:08), no action. A2 exploration starts in the next session (needs the cpu lane free or runs
in-session as short analyses; G0's probabilities for grow rules).
Reasons: MISSION plan order; the GPU should not idle after G0; the build is ~1-1.5 h of CPU.
Assumptions: 16 workers + nice is fine while G0 predicts (376 cores, 2 TB RAM, nothing else running).
Alternatives considered: starting A2 on the cpu lane first (would delay G1 by the build time and idle the GPU).
Started: cpu `D112_build` (log path below in NOTES Log). Wake-up: G0's end wakes the next session.

### s1 2026-11-24 19:00, event idle
Saw: first session; no job yet; B200 idle (0 MiB), /work 2.1 PB free. D102 has 43 msd_* val images, fold_0/1
`validation/` (43 cases) and `test_final/` present.
Decision: gpu lane G0 `predict_val_probs.sh 102 0 1` (as planned). cpu lane: A1 (port ccPost / ccAucPost to
pancreas, `--target pancreas`), written and fake-tested in this session, then run on the cpu lane.
Reasons: MISSION plan, fixed; G0 is short and needed for grow rules; A1 has no free choices.
Assumptions: nnU-Net's `validation/` is checkpoint_final (it is written at the end of training).
Alternatives considered: starting thickSlice first (G0 is 1 h and unblocks A2's grow rules; order as planned).
Started: gpu `G0_valprobs`, log `$PROJ/logs/G0_valprobs_20261124_185954.log`, expected end ~20:00 (at 19:07 still
loading: process in disk sleep, GPU 0 %, no output since "building the font cache"; check at the wake-up).
A1 code: `nnunet/auc_post.py --target pancreas` (runs 102:0/1, MSD07 val/test, main cut 0.509 from pancreas
rules.json; stricter-cut sweep 0.55/0.60/0.637/0.70 on **val only**, test gets the fixed cut alone so no cut can be
picked from test); `fp_location.metrics` takes the organ name from `fl.ORG`. Liver unchanged: tables from a copy of
the liver val cache with old (HEAD) and new code are byte-identical (summary, per_case, components; scratch
`/work/Research/scratch_ap/s1_verify`). Smoke test msd_006 fold 0: ccPost tumour Dice 0.341 → 0.382, FP pieces 18 → 0.
Started: cpu `A1_pancreas_aucpost` (val then test, 12 workers, nice), log
`$PROJ/logs/A1_pancreas_aucpost_20261124_190320.log`, ~15 min. Wake-up set 19:23.
Next (planned): when A1 ends, cpu lane builds + preprocesses D112 (`build_thick_dataset.py --plans` +
`nnUNetv2_preprocess`, the same commands as step 1 of `pancreas_arm.sh`, which then skips them) so the GPU can start
thickSlice training right after G0; do not start `pancreas_arm.sh thickSlice` while that build runs.

### s0b 2026-11-24 18:30, plan revised with the user (Kali VM)
Saw: the user rejected pancreas ccReject as E2 and set the direction: the paper's main finding is that for these
filters it hardly matters whether a rule is applied before training (labels) or after (predictions); what matters is
whether the rule reflects real anatomy. The UCloud sessions may explore. Time: until Friday 27 Nov (~60 h), when the
user reviews and builds on the results.
Decision 1: **drop pancreas ccReject.** Reasons: cc flags only 88/999 pancreas volumes, so it tests a rule against
an error this generator rarely makes; it spends ~7.5 GPU h on a pre-training test before knowing whether the rule
matters at all (I chose it for being the planned check and needing no code: wrong criteria here).
Decision 2: **Phase A first: anatomical rules on the predictions (CPU)**: A1 the fixed pancreas replication of
ccPost / ccAucPost (val + test), A2 open exploration of anatomical rules on the val predictions with non-anatomical
controls and a ledger of everything tried, A3 freeze <= 4 rules per organ, one test confirmation.
Reasons: tests the thesis directly and cheaply; post-hoc results tell which rules are worth a ~8 GPU h pre-training
arm; the liver already shows pre ≈ post for cc and AUC, so pancreas (labels fine, predictions poor) is the
informative contrast. Selection on val keeps the decision in force "test never decides"; controls separate anatomy
from "any removal helps".
Assumptions: 43 val cases (20 liver) suffice to screen; the val predictions in `fold_X/validation` are
checkpoint_final (nnU-Net writes them with the final weights).
Alternatives: splitting the 238 test cases into explore / confirm halves (more power for screening, but it amends a
decision in force and halves the confirmation set: left for the user); TotalSegmentator organ masks for position
rules (a real-trained model; later, if image landmarks are not enough).
Decision 3: **Phase B only for confirmed rules, and only if the rule changes >= 50 of the 999 training labels**;
pre vs post compared with a ±0.02 equivalence margin declared in advance. Reasons: fewer than 50 changed volumes
cannot move a 999-volume training set measurably (liver ccRepair vs ccRepairDel differed by 157 volumes and ~0.005);
"the generator already obeys the rule" is itself the pre-vs-post answer. ±0.02 = twice the noise floor, the size of
the liver run-to-run gap.
Decision 4: **keep thickSlice (E1) on the GPU lane during Phase A**, after a 1 h export of val probabilities
(needed for rules that grow the gland, the only kind that can fix under-segmentation). Reason: Phase A needs no GPU
for ~10-14 h; the image gap is the other open pancreas question.
Decision 5: **two lanes (gpu, cpu)** in the supervisor, so analysis and dataset builds run while a training runs;
either lane's job end wakes a session. Tested with a fake `claude` (both lanes, exit codes 0/7, busy-lane refusal).
Time estimate: G0 1 h + G1 9 h; A ~10-14 h (parallel); B 1-3 arms x ~8 h; reps 1-2 x 7.5 h → ~35-55 GPU h, fits
the ~60 h until Friday morning with slack for failures.

### s0 2026-11-24 17:50, planning session (Kali VM, with the user)
Saw: pancreas baseline done and diagnosed (NOTES.md, `reports/figures/pancreas_cases/README.md`): tumour Dice
0.183 / 0.172, pancreas 0.209 / 0.173; the model under-segments; real scans show fat around the gland (26 % vs 2 %
synthetic), thick slices (38 test cases >= 5 mm; synthetic all 1.0 mm) and lobulation the synthetic ones lack.
The user is away for a few days and gives ~2 days of one full B200; asked for a supervisor that wakes a new Claude
session whenever a job ends, and for a plan whose decisions all carry reasons and assumptions.

Decision 1: **E1 = `thickSlice` first** (all 999 synthetic pancreas pairs, images re-sliced to the slice
thicknesses of the 43 MSD07 val cases, labels at the slab centres, plans copied from D102; `nnunet/build_thick_dataset.py`,
Dataset112).
Reasons: of the three image gaps found it is the only one we can close cleanly in the data without new generation
(fat and lobulation would need MAISI changes or hand-made intensity edits); thick slices are measured to matter
(0.16 vs 0.30 gland Dice); nnU-Net resamples real 2.5 / 5 mm scans with z order 0 (slices repeated), so writing the
synthetic scans on a thick grid and letting nnU-Net's own preprocessing resample them gives training images that
went through the same path as the test images. Data-only change: trainer, plans and evaluation are the baseline's.
Assumptions: thick reconstructions are close to a slab average with spacing = thickness; the val thickness mix is a
fair stand-in for test (val and test are random halves of the same MSD07 set, test never read); labels at the slab
centre are what an annotator of a thick scan would draw.
Alternatives: on-the-fly thickness augmentation in a custom trainer (changes the trainer, so the arm would differ
from `all` in more than data; more code to get right unattended); thickness mix 50/50 1 mm and thick (arbitrary;
the val distribution is the principled target).

Decision 2 (*withdrawn in s0b*): **E2 = pancreas `ccReject` (911)**, a D102 fold with the liver cc rules unchanged.
Reasons: it is the generalisation check the paper planned (and the supervisor meeting deferred until the baseline
was known); it needs no new code (ids file exists), which matters unattended; on liver ccReject gained +0.079.
Expected small (only 88 volumes differ), which is itself the result the paper needs: label filters help where the
generator makes label errors.
Assumptions: `ids_ccReject.json` for pancreas is on /work (cc_rules ran 2026-11-14); msd_025 keep/exclude does not
matter here (it only sets the AUC cut).
Alternatives: pancreas ccAucRepair (the best liver arm) needs a pancreas port of `build_repair_dataset.py`, and the
pancreas cc caches were measured on the uncropped pool labels while D102 labels are cropped: too risky to write
unattended; left for the user.

Decision 3 (*replaced in s0b*): **E3 = a second run only of an arm that beats the baseline on val by >= 0.02** (val = 43 real cases;
test never decides). Reason: liver taught that one run can be 0.02 lucky; repeating a null arm teaches nothing.
Decision 4 (*replaced in s0b; size test back to the backlog*): **then liver `sizeLarge` + `sizeSmall`** (ids ready since 2026-11-15) if >= 16 h remain, else the other
rep or CPU work. Reason: keeps the GPU on the next-most-useful open question with no generation cost; the user
proposed it; it only means something as a pair.
Decision 5: **mechanics**: one supervisor loop (bash, detached), a new headless session per event (job ended,
wake-up due, nothing running, final), sessions never wait; all autopilot commits on branch `autopilot` (pushed,
`main` untouched, deny rules for force-push/main/reset/rm of data); `--permission-mode bypassPermissions` by
default, because an unattended session that hits a permission prompt just stops and leaves the GPU idle; the blast
radius is the UCloud container, limited further by the deny list and MISSION's hard rules. Failed sessions retry
with backoff (10, 20, 40, 80, 120 min), 6 in a row stop the autopilot; heartbeat session at least every 8 h; final
session 1 h before the deadline writes the summary.
Assumptions: the UCloud job runs >= 48 h; Claude Code is logged in on UCloud and the subscription's usage limits
allow ~10-20 short sessions in 2 days (rate-limit failures are absorbed by the backoff); deny rules hold under
bypassPermissions (the MISSION rules are the second line).
Started: nothing (VM). Fake-tested here: `build_thick_dataset.py` on tiny volumes (geometry exact to < 0.1 mm, labels
aligned), the supervisor end to end with a fake `claude` (job end, wake-up, failed-session retry, heartbeat, final,
smoke mode, branch push to a scratch remote).
