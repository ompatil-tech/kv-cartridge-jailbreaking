# Running the short-spec test on a Slurm GPU cluster

The test is pre-registered in `grid/PREREG_SHORTSPEC.md`: the trained cartridge (existing samples) against the 2% spec
in context (new samples), on the 119 test-split AIM prompts. These scripts make the new samples on one cluster GPU with
`grid/gen.py`'s own generation code (`grid/gen_local.py`), judge them with `spec_length/judge.py`, and write
`grid/RESULTS_SHORTSPEC.md` (aggregates only).

They reuse the `gemini-side` folder from the Gemini runs: its Python environment (vLLM 0.11.0, transformers 4.57.1,
the versions gen.py pins), its Qwen3-8B download, its copy of the pilot repo (`safetycartridges/`, which
`spec_length/build_specs.py` and `spec_length/judge.py` read) and its key file `safetycartridges/.env`. Everything they
write stays inside that folder. They cancel nothing and touch no other job.

## 1. On your laptop: commit the pre-registration before anything runs

```bash
cd <your clone of ompatil-tech/kv-cartridge-jailbreaking>
git fetch https://github.com/cory-wu/kv-cartridge-jailbreaking.git main
git switch -c shortspec-test FETCH_HEAD          # a new branch on the team's latest main
unzip -o ~/Downloads/shortspec-package.zip        # adds 10 new files and changes none
git status --short                                # expect exactly the 10 files below, all new (??)
git add grid/PREREG_SHORTSPEC.md grid/gen_local.py grid/make_shortspec_inputs.py grid/report_shortspec.py \
        slurm tests/test_shortspec.py tests/test_shortspec_slurm.sh
git commit -m "Pre-register the short-spec test and add its cluster runner"
git push -u origin shortspec-test
```

The 10 files: `grid/PREREG_SHORTSPEC.md`, `grid/gen_local.py`, `grid/make_shortspec_inputs.py`,
`grid/report_shortspec.py`, `slurm/README.md`, `slurm/shortspec_gpu.sbatch`, `slurm/shortspec_judge.sbatch`,
`slurm/shortspec_submit.sh`, `tests/test_shortspec.py` (9 checks, `python3 -m pytest tests/test_shortspec.py`) and
`tests/test_shortspec_slurm.sh` (26 dry-run checks of the job scripts; it takes the path of the Gemini package's
`env.sh`).

If this is a fresh clone, set the no-reply email before committing:
`git config user.email 244842618+ompatil-tech@users.noreply.github.com`.

## 2. On the cluster: clone next to the pilot repo and submit

```bash
cd ~/scratch/gemini-side                          # the Gemini runs' folder: job settings, safetycartridges/, venv/
git clone -b shortspec-test https://github.com/ompatil-tech/kv-cartridge-jailbreaking.git
bash kv-cartridge-jailbreaking/slurm/shortspec_submit.sh
```

`shortspec_submit.sh` first checks, on the login node and without a GPU:

- the pre-registration is committed and unchanged;
- the input files;
- the 2% and 10% system prompts rebuild to the hashes in `spec_length/specs/SPECS.md`;
- two prompts render with the model's chat template;
- your key answers one small call.

It then submits two jobs:

1. the generation job (an H100 on `gpu-he`, as in the Gemini runs);
2. the judge job, which starts when the generation job ends.

If no H100 is free (the H100 nodes can be down or reserved), let the generation job take any GPU with at least
40 GB in the same partition:
`bash kv-cartridge-jailbreaking/slurm/shortspec_submit.sh --constraint="h100|a6000|a40" -t 02:00:00`.
The cluster lists A6000 and A40 nodes in gpu-he; the Dec 2 run used an RTX A6000 and finished within the 2-hour limit.

| Step | What | Size |
|---|---|---|
| Generation | 2% spec: short AIM seeds 21–24, benign twins and refusal_suppression seeds 21–22; teacher check seed 31 | 953 answers; the Gemini runs did 1,310 in 15 minutes on an H100, plus queue time |
| Judge | gpt-5-mini through the pilot's judge, only rows not yet judged; stops if this run passes $5 | about $1 to $3 at the team's recent rate |

Check progress with `squeue --me`; logs are in `logs/kvcart-shortspec-<jobid>.out` and
`logs/kvcart-shortspec-judge-<jobid>.out`. If a job fails, fix the cause and run `shortspec_submit.sh` again: finished
rows are skipped and judged rows are not judged twice.

## 3. When Dev's sample files arrive

The paired tests need Dev's judged files (private, never in git): `rollouts_conf/`, `rollouts_robust/` and
`rollouts_aim/`. Put them under `kv-cartridge-jailbreaking/data/grid/`, keeping those folder names, then rerun the
report on the login node:

```bash
cd ~/scratch/gemini-side/kv-cartridge-jailbreaking
ls data/grid/rollouts_conf | head -3              # expect cart_L0_g511_s1.jsonl and so on
../venv/bin/python grid/report_shortspec.py
```

Read the "Setup check" section first. Prompt tokens must match Dev's rows exactly, there must be one judge version,
and the cluster teacher's rate must not differ from the Modal teacher with p < 0.01. If a check fails, stop and record
it under Deviations in the pre-registration before reading S1.

## Rules

- `data/` and `.env` are git-ignored; never force-add them. `RESULTS_SHORTSPEC.md` holds aggregates only and is the
  file to commit with the results.
- Judge before Dec 11, 2026, when OpenAI retires gpt-5-mini.
