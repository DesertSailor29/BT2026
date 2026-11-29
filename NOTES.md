# Project notes

Loaded every session (via CLAUDE.md): keep it short and true. Everything else is in `notes/` and read only when needed
(index at the bottom). Finished results → `notes/RESULTS.md`; old log entries → `notes/LOG.md`.

## Current state (2026-11-18)
- **Liver study done on checkpoint_final** (111 LiTS test, tumour Dice; baseline `all` 0.303): ccReject 0.382,
  ccRepair 0.375, ccRepairDel 0.370, ccAucRepair 0.403 (rep2 0.381); all four Holm-significant. But a test-time cc
  postprocessing (ccPost) gives the baseline the same gain (0.381), and ccAucPost most of the AUC gain; under ccPost
  only ccAucRepair stays ahead (f0 +0.031 Holm 0.002, rep2 +0.014 Holm 0.09) → the AUC-training edge is not robust
  across runs. Details `notes/RESULTS.md`, `reports/data/test_eval_liver/`, report `Research/4 - Liver filter arms -
  test results.pdf` (19 pages, VM only; rep2 in every chart/table since 2026-11-16, checkpoint_best not yet).
  The two ccAucRepair runs differ by 0.022 (p 7e-5; `all` pair 0.004) → noise floor too small for arm-vs-arm claims.
- **checkpoint_best done** (secondary): no late overfitting of ccReject (best 0.333 vs final 0.382); only ccAucRepair
  (0.378, rep2 0.381; baseline 0.315) beats the baseline at both checkpoints; under ccPost at best the cc arms fall below
  the baseline and the AUC arms are n.s. (+0.014 / +0.009). Numbers `notes/RESULTS.md`. Not yet in report 4.
- model_diff figures (`nnunet/model_diff_figures.py`, `reports/figures/model_diff/`) committed 2026-11-16.
- **New experiments paused** until the findings are presented to the supervisor (size test ids ready, stricter cut,
  tumour-free generation, pancreas arms → `notes/BACKLOG.md`). Pancreas: measured only (`notes/RESULTS.md`).
- **Supervisor meeting held**: agreed to run the pancreas baseline (`all` + `all_rep2`), test it, then decide the
  next step from how pancreas behaves (its synthetic scans lack the liver's obvious visual faults).
- **Pancreas baseline done** (2026-11-18 13:57; 238 MSD07 test): tumour Dice 0.183 / 0.172 (rep2 − f0 −0.011, p 0.84),
  pancreas Dice only 0.209 / 0.173 (medians 0.13 / 0.09); much weaker than liver. Numbers `notes/RESULTS.md`.
  **Why it misses** (`reports/figures/pancreas_cases/README.md`, numbers `case_diagnostics/summary.md`): ~80 % of
  the reference gland predicted as background (under-segmentation, no label swap); fails on fat around/in the gland
  (26 % of real test, 2 % of synthetic; gland Dice 0.15 vs 0.30) and 5 mm slices (0.16 vs 0.30); synthetic glands
  are smooth, unlobulated, in uniform grey tissue → an image-appearance gap a volume filter cannot fix.
  All committed (runner, eval summary + per-case CSVs in `reports/data/test_eval_pancreas/`, figures).
- **Pancreas ccPost hurts** (A1, test 238): tumour Dice 0.183 → 0.163 / 0.172 → 0.139, lesion recall 0.55 → 0.35
  (fragmented predicted gland); ccAucPost adds nothing. Numbers `notes/RESULTS.md`.
- **Autopilot finished 2026-11-28 23:10 (s49, stopped early, all declared work done; no jobs running)**: final
  summary at the top of `notes/AUTOPILOT.md` (merged into main). Key: pre ≈ post on both organs on 2-run means
  (liver ccRepair vs baseline+ccPost −0.006 equivalent; pancreas minLesRepair vs +minLes +0.005 equivalent); liver
  tumTouch/pos on predictions confirmed, nothing adds to ccPost, L2 probability rules null; pancreas gain = threshold
  0.1 + small-piece removal (+0.02, anatomy adds nothing), thickSlice −0.016; L3 size arms (2 runs each): Large 0.421,
  Rand 0.410, Small 0.112 → primary Large − Rand +0.011 [−0.010, +0.031] not met; both subsets > full ccAucRepair
  (hint → E1-E4); L1c contrast-phase gap (test all contrast-enhanced, pool mostly non-contrast). Ledger
  `reports/data/post_rules/ledger.md`; size/phase `reports/data/test_eval_liver/{size,phase}/`; MISSION `autopilot/MISSION.md`.
## Next steps
0. **Findings reviewed** (report 6, claude.ai/artifact/VjTEV8fNnLZDBK2XcCmrpt): user + supervisor pick the next
   direction (recommended A: MAISI `modality` contrast test first, then E1-E3 with ≥ 3 runs) and the paper target.
1. **Supervisor deck built** (`Research/5 - Liver filter arms - supervisor slides.pptx`, VM only; 13 main + 8 backup
   slides, speaker notes): user reviews it in PowerPoint, then present. Rebuild: `reports/slides/make_assets.py <dir>`
   (charts + CT crops, scratchpad venv) → `NODE_PATH=… node reports/slides/build_deck.js <dir> <out.pptx>
   <pptx skill>/scripts/apply_theme.js`; needs `nodejs npm libreoffice-impress` (installed on the VM 2026-11-16).
2. **Pancreas baseline done + diagnosed**: discuss with the user (and supervisor) the appearance gap (fat, lobulation,
   thick slices) and options (thick-slice/blur augmentation, MAISI fatty glands, real data) vs training filter arms.
3. **Follow-up "fewer synthetic volumes beat all 999"** (user, 2026-11-28, parked for later): design E1-E4 in
   `notes/BACKLOG.md` (top entry); user decides scope / autopilot / supervisor first, then write a declared plan.
4. Add the checkpoint_best results to report 4 (`reports/liver_results/build.py`; rep2 is in since 2026-11-16).
   Builds need a venv with pandas/matplotlib/Pillow (Kali VM has none; one-off venv in the session scratchpad).

## Decisions in force (full records + reasons: `notes/DECISIONS.md`)
- Option B (automatic filtering of MAISI volumes); training on synthetic only; LiTS = test (111) + real val (20, for
  checkpoint selection); pancreas (MSD07, 43 val / 238 test) as a secondary generalisation check with the liver rules.
- Pool: 999 liver + 999 pancreas, Path A size sweep, 512³ @ 0.8×0.8×1.0, MAISI out of the box (no QC retries).
- Arms: ccReject (343) → ccRepair (999) → ccRepairDel (842) → ccAucRepair (999); AUC cut 0.5475 (lits_049 excluded from
  the real reference); liver HU check dropped as a filter.
- Analysis: exploratory; per-case tumour Dice, baseline = mean of the two `all` runs, Holm over 4 + 0.01 noise floor;
  checkpoint_final primary, checkpoint_best secondary; ccPost/ccAucPost exploratory (declared after the results).
- Supervisor meeting (2026-11-17): run + test the pancreas baseline first; next steps decided from its behaviour.
- Autopilot (2026-11-24): rules on predictions first (val screen, test confirms frozen rules), then pre arms for winners;
  `autopilot/MISSION.md`, branch `autopilot`.

## Open questions
- Report the main results with or without ccPost (main analysis was fixed as 'saved predictions' before results)?
- Pancreas arms: which to train; msd_025 (isodense, sets cut 0.509): keep (recommended) or exclude?
- MIDL full paper (~3 Dec, soft) or short paper (~15 Apr)?
- UCloud job time limit (unknown).

## Where things are
- `notes/RESULTS.md` finished experiments + numbers · `notes/DECISIONS.md` all decisions with reasons ·
  `notes/LOG.md` full history (grep it) · `notes/BACKLOG.md` parked ideas · `notes/PAPER.md` what the paper must
  say/defend · `notes/MAISI.md` MAISI gotchas, versions, thesis numbers, data paths.
- Plans: `plans/PLAN_training.md` (filter rules, evaluation), `plans/PLAN_followups.md` (ccAucPost, size split).
- UCloud how-to: `maisi/GUIDE.md`. Figure styles: `maisi/viz.py` (CT), `reports/style/` (charts, diagrams, reports).
- Reports (PDFs in `Research/`, VM/Mac only, numbered `N - Title.pdf`): 1 plan (claude.ai/artifact/UBHmWwPop8ZisdTPimgMoG),
  2 liver measurement findings (claude.ai/artifact/M6LL95w17E8qF9hyekgFyE), 3 pancreas findings
  (claude.ai/artifact/8BbNZK8t6NuPZzd88W1xt9), 4 liver test results (`reports/liver_results/`), 6 findings review + next directions
  (claude.ai/artifact/VjTEV8fNnLZDBK2XcCmrpt). Blind review page:
  claude.ai/artifact/DARpa2rdB7a6fYBsu5PBbv.

## Log
- 2026-11-29 18:50 (kali): Per user pulled (autopilot merged) and reviewed all findings → visual findings review + next directions: claude.ai/artifact/VjTEV8fNnLZDBK2XcCmrpt, PDF `Research/6 - Findings review and next directions.pdf` (source in the session scratchpad, not in the repo). Recommends direction A: distribution matching (MAISI modality 1/2/3 contrast test ~1 GPU h → E1-E3 composition, ≥ 3 runs → phase-matched pool or HU augmentation); report liver results with ccPost; MIDL short paper rather than 3 Dec.
- 2026-11-29 18:40 (UCloud): Per user force-added the 14 autopilot CSVs (post_rules, size, phase, failure) and merged `autopilot` into main (NOTES conflict: kept autopilot version, smoke-test log line moved to `notes/LOG.md`).
- 2026-11-29 18:30 (UCloud, new CPU session): previous GPU job ended after the autopilot stop (last write 22:57 on 11-28, no jobs were running) → nothing interrupted; all results on `origin/autopilot`; 14 per-case/per-volume CSVs (gitignored `*.csv`) only in `$PROJ`, not committed.
- 2026-11-28 23:10 (UCloud autopilot s49): cpu L3_final_eval done (exit 0): sizeSmall 2 runs 0.112, −0.191 vs baseline; primary Large − Rand +0.011 [−0.010, +0.031] unchanged (not met). Final summary written early (top of `notes/AUTOPILOT.md`), `ap stop`; no jobs running → UCloud session can be stopped.
- 2026-11-28 22:50 (UCloud autopilot s48): gpu L3_sizeSmall_rep2 done (exit 0; D104 f7, val tumour 0.117): test tumour 0.117 vs baseline 0.303, −0.186 [−0.255, −0.120]; sizeSmall runs 0.106/0.117. Started cpu `L3_final_eval` (`$PROJ/logs/L3_final_eval_20261128_224429.log`: size_eval + phase_eval). GPU idle, nothing left for it.
- 2026-11-28 20:20 (UCloud autopilot s47): cpu L1c_phase done (exit 0, 111/111): test aorta median 143 HU (pool 94); phase test 0 NC / 3 art / 45 PV / 63 late vs pool 612 / 45 / 2 / 340 → contrast-phase gap (descriptive). gpu Small_rep2 epoch ~920, test ~21:20. Nothing new started.
