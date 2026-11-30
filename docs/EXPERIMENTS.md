# Experiments: commands behind each result

Every command below is the one recorded in the archived run metadata of the paper's results,
with machine paths removed. Run them from the repository root. Seeds are 42, 3407 and 2026
throughout; `<s>` stands for the seed, `<k>` for a Sleep-EDF fold (0–9).

Training writes `runs/<run_root>/<timestamp>/` (the `run_root` key of each configuration);
`<run>` below means that directory. Evaluation writes one *member* directory
(`epoch_outputs.npz`, `metrics.json`, `evaluation_metadata.json`); scoring and comparison
scripts read members.

## Entry points

Training and evaluation go through a thin wrapper that selects the input convention or the
ablated model; the wrapper then calls the unchanged `eeg_train.py` / `eeg_train_kd.py` /
`eeg_eval.py`.

| Wrapper | Used for |
|---|---|
| `src_sol/eeg_norm_wrapper_20260929.py` | training-set constant scaling (`normalization: global_per_lead`) |
| `src_sol/eeg_modules_wrapper_20260923.py` | per-recording z-scoring (the model YAML selects WSFNet) |
| `src_sol/eeg_shamscale_wrapper_20261007.py` | sham scaling (`normalization: permuted_scale`) |
| `src_sol/eeg_modules_ablation_20261009.py` | ablations A3, A3b, A4, A5 (modified model classes) |
| `src_sol/eeg_usleep_norm_20261015.py` | U-Sleep under either convention |

`--trainer kd` selects `eeg_train_kd.py`, which implements random-lead training
(`kd_mode: random_lead`, no teacher, `kd_alpha: 0`); `--trainer train` selects `eeg_train.py`.

Test-split inference uses `src_sol/eeg_official5463_test_eval_20261008.py` (same forward pass as
`eeg_eval.py`, which only allows cross-lead inference on validation). Scripts that read test
members require the explicit flag `--allow-development-test`.

## Scoring and paired comparison (used by every SHHS experiment)

A *spec* lists the members to score:

```json
{"groups": [{"name": "constant_seed42/c4", "members": ["<member dir>"], "forward_passes": 1}]}
```

```bash
# official SHHS rules: leading/trailing wake trimmed, unscorable epochs removed;
# record-level bootstrap for absolute-metric intervals
python src_sol/eeg_official5463_rescore.py --spec <spec.json> --output <out.json> --bootstrap 2000 \
    [--allow-development-test]

# paired, record-level bootstrap difference candidate - reference (validation members)
python src_sol/eeg_official5463_paired_compare.py --candidate <member> --reference <member> \
    --scale-lead c4 --output <out.json> --resamples 2000
# the same on test members
python src_sol/eeg_official5463_test_paired_compare_20261008.py --candidate <member> --reference <member> \
    --scale-lead c4 --output <out.json> --resamples 2000 --allow-development-test
```

## Tables II–IV and VI, Figs. 6–7: constant versus per-recording scaling (SHHS)

| Arm | Seed 42 | Seeds 3407, 2026 |
|---|---|---|
| constant | `configs/official5463/mw_random_lead_globalnorm_seed42.yaml` | `configs/official5463/n3_multiseed_20260929/mw_random_lead_globalnorm_seed<s>.yaml` |
| per-recording | `configs/official5463/mw_random_lead_seed42.yaml` | `configs/official5463/n3_multiseed_20260929/mw_random_lead_seed<s>.yaml` |

```bash
# train (constant; use eeg_modules_wrapper_20260923.py for per-recording)
python src_sol/eeg_norm_wrapper_20260929.py train --trainer kd --config <config>

EVAL="--device cuda:0 --precision fp32 --batch-size 16 --num-workers 0 --file-cache-policy drop_after_load"
# validation, C3-A2 and C4-A1 (the same checkpoint reads either lead)
python src_sol/eeg_norm_wrapper_20260929.py eval --run-dir <run> --split val $EVAL --output-dir <val>/c3
python src_sol/eeg_norm_wrapper_20260929.py eval --run-dir <run> --split val $EVAL --output-dir <val>/c4 \
    --inference-lead c4 --alternate-data-dir data/EEG_shhs_c4
# test, C4-A1 (the normalisation is read from the run's eeg_train.yaml)
python src_sol/eeg_official5463_test_eval_20261008.py --run-dir <run> --split test --allow-development-test $EVAL \
    --inference-lead c4 --alternate-data-dir data/EEG_shhs_c4 --allow-cross-lead-test --output-dir <test>/c4
```

Then score each member and compare constant − per-recording per seed (`--scale-lead c4`).
The released `checkpoints/*` are these six runs; pass `--run-dir checkpoints/constant_seed42`
etc. to evaluate them directly.

## Table V, Figs. 7 and 9: sham-scale control (validation)

Configs: `configs/official5463/shamscale_20261007/mw_random_lead_shamscale_seed<s>.yaml`.

```bash
python src_sol/eeg_shamscale_wrapper_20261007.py train --trainer kd --config <config>
python src_sol/eeg_shamscale_wrapper_20261007.py eval --run-dir <run> --split val $EVAL --output-dir <sham>/c4 \
    --inference-lead c4 --alternate-data-dir data/EEG_shhs_c4
```

Score, then compare against the constant and per-recording validation members of the same seed
(`--scale-lead c4`). The paper reports Δalign = constant − sham and Δaug = sham − per-recording.

## Night-level output correction (Section IV-A, Appendix C-A)

Fits a class-wise logit offset in log(σ_r/c) on validation and applies it to test, for each arm:

```bash
python src_sol/eeg_dualref_screen_20261014.py                                   # constant arm
python src_sol/eeg_dualref_screen_20261014.py --arm mw_random_lead --output-dir runs/analysis/dualref_screen_20261014/perrecording_arm
```

## Amplitude statistics of the training split (Sections I, IV-A; Appendix B)

ρ(σ_r, N3 fraction), the constants c and where 75 µV lands under each convention:

```bash
python src_sol/eeg_sigma_composition_20261014.py --splits train val --bootstrap 2000
```
## Section IV-B: other central lead, U-Sleep

C3-A2 validation uses the `<val>/c3` members above, scored and compared with `--scale-lead c3`.

U-Sleep (our implementation of Perslev et al., `third_party/braindecode_usleep`), trained on C3-A2
with learning rate 1e-4, configs `configs/usleep_norm_20261015/{u1_perrecording,u2_constant}_seed<s>.yaml`:

```bash
python src_sol/eeg_usleep_norm_20261015.py train --config <config> --run-dir runs/eeg_train_usleep_official5463/<arm>_seed<s>
python src_sol/eeg_usleep_norm_20261015.py eval --run-dir <run> --split val --device cuda:0 --precision fp32 \
    --batch-size 2 --num-workers 0 --file-cache-policy drop_after_load --output-dir <usleep>/c4 \
    --inference-lead c4 --alternate-data-dir data/EEG_shhs_c4
python src_sol/eeg_official5463_paired_compare.py --candidate <u2>/c4 --reference <u1>/c4 \
    --scale-lead c4 --output <out.json> --resamples 2000 --seed 42
```

## Table VII, Fig. 7: Sleep-EDF SC-78 (XSleepNet folds)

```bash
python data/preprocess.py --dataset sleepedf
for phase in fetch-metadata labels signals splits; do
    python src_sol/eeg_sleepedf_author_protocol_20261019.py --phase $phase
done
```

Configs: seed 42 `configs/sleepedf_paper_sc78_20261019/{base,global}_fold<k>_seed42.yaml`;
seeds 3407 and 2026 `configs/card1_serial_20261026/sleepedf/{base,global}_fold<k>_seed<s>.yaml`.
`base` is per-recording (`eeg_modules_wrapper_20260923.py`), `global` is constant scaling with the
fold's own training constants (`eeg_norm_wrapper_20260929.py`). Each fold stops early on its own
validation participants and is evaluated on its held-out participants:

```bash
python <wrapper> train --trainer train --config <config>
python <wrapper> eval --run-dir <run> --split test --allow-development-test --device cuda:0 --precision fp32 \
    --batch-size 16 --num-workers 0 --file-cache-policy drop_after_load --output-dir <edf>/<arm>_fold<k>_seed<s>
# pool the ten held-out folds (in fold order) into one out-of-fold member
python src_sol/eeg_sleepedf_pool_oof.py --seed <s> --output-dir <edf>/pooled/<arm>_seed<s> \
    --fold-dirs <edf>/<arm>_fold0_seed<s> ... <edf>/<arm>_fold9_seed<s>
# participant-clustered paired bootstrap, global - base
python src_sol/eeg_subject_paired_compare.py --reference <edf>/pooled/base_seed<s> \
    --candidate <edf>/pooled/global_seed<s> --output-dir <out> --dataset sleepedf \
    --bootstrap 2000 --seed 42 --allow-development-test
```

## Table VIII: amplifier gain error (validation, CPU)

```bash
python src_sol/eeg_deploy_robustness_val_20261026.py
```

Multiplies the filtered validation signal by g ∈ {0.5, 0.71, 1, 1.41, 2} before the frozen scaling
and scores every seed of the constant and per-recording checkpoints. It reads the trained runs
from `runs/eeg_train_shhs_official5463_*` (the layout written by the training commands above).

## Low-amplitude nights (Section IV-C), Table XIII

The tertile analysis and the signed contrast G read the test members of the main models and the
U-Sleep validation members:

```bash
python src_sol/eeg_two_sided_signature_20261016.py
```

## Table IX: ablations

| Arm | Config | Wrapper |
|---|---|---|
| A1 no waveform tokens, A2 epoch-mean token, A6 no auxiliary head, A7 no contrastive term | `configs/ablation_20261009/<arm>_seed<s>.yaml` | `eeg_norm_wrapper_20260929.py` |
| A3 no amplitude feature, A4 input-independent mix, A5 no local residual | `configs/ablation_phase2_20261010/<arm>_seed<s>.yaml` | `eeg_modules_ablation_20261009.py` |
| A3b no amplitude feature, per-recording | `configs/ablation_phase2_20261010/a3b_noamplitude_base_seed<s>.yaml` | `eeg_modules_ablation_20261009.py` |

```bash
python <wrapper> train --trainer kd --config <config>
python <wrapper> eval --run-dir <run> --split val $EVAL --output-dir <abl>/c4 \
    --inference-lead c4 --alternate-data-dir data/EEG_shhs_c4
python src_sol/eeg_ablation_test_eval_20261014.py --run-dir <run> --split test --allow-development-test $EVAL \
    --output-dir <abl_test>/c4 --allow-cross-lead-test --inference-lead c4 --alternate-data-dir data/EEG_shhs_c4
```

Each arm is compared with the reference of the same seed and convention (constant scaling; per-
recording for A3b) with the paired compare scripts, `--scale-lead c4`. The interval margin of
Appendix A:

```bash
python src_sol/eeg_ablation_mde_20261012.py --comparisons <dirs of the validation comparison JSONs> \
    --null-calibrate --permutations 10000 --seed 42 --output-dir <out>
```

## Table X: lead use

```bash
# C3-A2 on test, then the probability average with the C4-A1 test member
python src_sol/eeg_official5463_test_eval_20261008.py --run-dir <constant run> --split test --allow-development-test \
    $EVAL --output-dir <test>/c3
python src_sol/eeg_probability_average.py --allow-development-test --label pa_seed<s> \
    --members <test>/c3 <test>/c4 --output-dir <test>/pa
python src_sol/eeg_official5463_test_paired_compare_20261008.py --candidate <test>/pa --reference <test>/c4 \
    --scale-lead mean --output <out.json> --resamples 2000 --allow-development-test
```

C4-only control, configs `configs/card1_serial_20261026/shhs_c4only/c4only_globalnorm_seed<s>.yaml`:

```bash
python src_sol/eeg_norm_wrapper_20260929.py train --trainer train --config <config>
python src_sol/eeg_norm_wrapper_20260929.py eval --run-dir <run> --split val $EVAL --output-dir <c4only>/val
python src_sol/eeg_official5463_test_eval_20261008.py --run-dir <run> --split test --allow-development-test \
    $EVAL --output-dir <c4only>/test
# random-lead checkpoint on C4-A1 minus C4-only model
python src_sol/eeg_official5463_test_paired_compare_20261008.py --candidate <test>/c4 --reference <c4only>/test \
    --scale-lead c4 --output <out.json> --resamples 2000 --allow-development-test
```

## Table XI: CPU cost

```bash
python src_sol/eeg_deploy_efficiency_20261026.py run
```

Times one 200-epoch window per batch (FP32, 1 and 8 threads, 10 warm-up and 60 timed repeats,
`taskset`-pinned), counts parameters and FLOPs, and times EDF reading and filtering.

## Table XII, Fig. 8: context-free versus contextual head

```bash
python src_sol/eeg_local_context_export_20261020.py --arm constant   # both heads, validation, seed 42, C4-A1, CPU
python src_sol/eeg_local_context_analysis_20261020.py                # strata, transition epochs, report
```

## Analysis scripts and the archived layout

`eeg_deploy_*`, `eeg_dualref_screen_*`, `eeg_two_sided_signature_*`, `eeg_local_context_*` and
`eeg_n2n3_diagnosis_*` locate their inputs by the run and member paths used when the paper was
produced (for example `runs/analysis/official5463_test_once_20261008/members/<arm>_seed<s>/c4`;
the constants at the top of each script list them). Write the evaluation members to those paths,
or edit the constants, before running them.
