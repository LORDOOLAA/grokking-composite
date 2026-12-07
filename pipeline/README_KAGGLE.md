# Stage B on Kaggle: run sheet

This finishes the composite-modulus grid on a free Kaggle GPU instead of your laptop.
Same plan, same seeds, same recipe. The job checks its run list against a hash before it starts
and refuses to run if that list is not identical to the one your laptop has been filling in, so
the two halves cannot drift apart.

What it costs: nothing. Kaggle gives 30 GPU-hours per week, and the remaining ~1,400 runs should
take 3 to 6 of them.

Do not use your own laptop for this. That was the point.

There are two ways to run it. Both work; pick by how much attention you want to give it.

- **Background (step 5B)** starts it and closes the browser. Best from a phone.
- **Watching (step 5A)** prints one line per finished run. Best if you are sitting at a computer.

---

## Step 0. Account setup (5 minutes, once)

1. Go to kaggle.com and sign in, or register with your own email.
2. Click your avatar, top right, then **Settings**.
3. Verify your phone number there. You need this: Kaggle only offers the GPU and Internet
   switches to a verified account.

## Step 1. Put the kit and your ledger in a Kaggle Dataset

This is the folder Kaggle hands to the notebook. You upload it once, then replace the ledger
file in it after each session.

1. On kaggle.com click **Create**, then **Dataset**.
2. Drag in both files from the folder I sent you:
   - `stageb-kaggle.zip`
   - `ledger.jsonl` (from your laptop, `results\stageB\ledger.jsonl`)
3. Title it `stageb`. Leave it **Private**.
4. Click **Create** and wait for it to finish processing.

Kaggle unzips a zip you upload, so you do not need to unpack anything yourself. After processing
you will see a folder called `stageb-kaggle` holding the kit files, next to `ledger.jsonl`.
The first cell looks for the kit wherever Kaggle put it, so the exact path does not matter.

## Step 2. Make the notebook

1. Click **Create**, then **Notebook**.
2. In the editor, open the **File** menu (top left) and choose **Import Notebook**.
   Pick `stageb_kaggle.ipynb` from the folder I sent you.
3. If there is no Import Notebook option: make a blank notebook and paste the four code cells
   from `stageb_kaggle.ipynb` in order. Same thing, just slower.

## Step 3. Three settings before anything runs

In the **Settings** pane on the right of the editor:

1. **Accelerator** to `GPU T4 x2`. If that is not offered, `GPU P100` works too: it uses one
   card and takes roughly twice as long.
2. **Internet** to **On**. The setup cell downloads the code repository.
   If the switch is missing or greyed out, the phone is not verified yet (step 0.3).
3. **Input**, then **Add Input**, then **Your Datasets**, then `stageb`. The files then sit
   under `/kaggle/input/datasets/<you>/stageb/`, and the kit inside an unzipped folder there.
   You do not need to know the exact path: the first cell finds it.

Changing the accelerator restarts the session, so set it before you run anything.

## Step 4. Run the first three cells and read what they print

Run them top to bottom. The first is instant, the second about two minutes, the third a few
seconds.

Cell 1 must print this, with your own numbers (yours may differ by a few, that is fine):

```
kit found as a folder at /kaggle/input/datasets/<you>/stageb/stageb-kaggle
plan: 4310 run_ids, sha256 716e4d1b7efb8ab8249365e0dcafec50893a8f2ace6ff1e681695911df0dbfc9
PLAN OK: identical to the laptop plan, so the run_ids match.
already done: 2913 of 4310   still to run: 1397
```

If it says `PLAN MISMATCH`, stop and send me the output. Nothing has run.

Cell 2 must end with `setup done`, and shows the GPU it found. If it says
`pip install failed ... Internet must be ON`, go back to step 3.2.

Cell 3 must print `SMOKE PASSED`. This is the real check: two tiny training runs on the GPU,
with the trace read back. If it prints `SMOKE FAILED`, stop and send me the output. Do not go on
to cell 5.

Cell 4 is optional, takes about a minute, and I would like you to run it once: it re-runs one run
your laptop already finished, then prints every recorded field side by side. Send me that table.
It answers whether the two machines reproduce the same run for the same seed, which is a sentence
I need for the methods. It writes nothing to the grid's ledger. `PROBE MATCH` and `PROBE DIFFERS`
are both useful answers; neither is an error.

## Step 5. The long run

### 5A. Watching it

Run cell 5 and leave it alone. It prints one line per finished run and stops itself at 7.5
hours, which is well inside Kaggle's 12-hour session limit, then prints `SESSION DONE`.
Keep the browser tab open.

### 5B. In the background (recommended)

1. Click **Save Version**, top right.
2. Choose **Save & Run All (Commit)**. Leave the advanced options alone.
3. Click **Save**. You can close the browser now; it runs on Kaggle's machines.
4. Kaggle notifies you when it finishes (check the bell icon; email alerts can be turned on in
   Settings). Then open the notebook, open the new version's **Output** tab, and download
   `ledger_TO_UPLOAD.jsonl`.

Either way: do not click Stop on the session. If it looks stuck, wait ten minutes. One run can
take a minute, and a line only prints when a run finishes.

## Step 6. Send me the ledger

Download `ledger_TO_UPLOAD.jsonl` (from the file browser at `/kaggle/working/`, or from the
version's Output tab). It holds every row, the old ones and the new ones. Send it to me.

The last lines tell you where you stand:

```
SESSION DONE: 1397 runs finished (1397 ok, 0 failed), 0 never started, 4.10 h elapsed
ledger now holds 4310 ok rows of 4310 planned; 0 still missing
```

If it says `0 still missing`, the grid is done. If it says some are still missing, send me the
ledger anyway and we do one more session: put the new file into the dataset (step 1 again,
replacing `ledger.jsonl`), then run cell 5 again. Nothing is redone.

## If something goes wrong

- **`Could not find the kit`**: step 3.3 was skipped, or the dataset is not attached to this
  notebook. The cell searches all of `/kaggle/input` for `scripts/kaggle_driver.py`, so if it
  cannot find it, the files are not there.
- **`pip install failed`**: Internet is off (step 3.2), or the phone is not verified (step 0.3).
- **`SMOKE FAILED`**: the accelerator is not set (step 3.1). Set it and run cells 1 to 3 again.
- **The session dies on its own**: nothing before this session is lost. The ledger you uploaded
  is never modified. Download whatever ledger is there, put it in the dataset, run again.
- **Slower than 3 to 6 hours**: normal on a P100, or on a busy machine. It stops itself and
  keeps everything.
- **`PLAN MISMATCH`**: the code on Kaggle is not the code I sent. Re-download the zip.

## Two rules

1. Do not edit the code cells. The run list is checked against a hash at the start, and an
   edited cell either fails that check or produces rows that will not merge with the laptop's.
2. One session at a time. Two copies writing the same ledger would give one run two rows.

## What is in the zip

| file | what it is |
|---|---|
| `stageb_kaggle.ipynb` | the notebook you import |
| `README_KAGGLE.md` | this sheet |
| `scripts/kaggle_driver.py` | the Kaggle driver: plan check, resume, deadline, durable rows, the seed probe |
| `scripts/runner.py` | the laptop driver, unchanged: same run_ids, same row format |
| `scripts/law.py` | the fitted laws the width grid comes from, unchanged |
| `scripts/analyze.py`, `scripts/timing.py` | unchanged, for the analysis afterwards |
| `scripts/verify_stageB.py` | the integrity checker I run on the ledger |
| `plan_stageB_ids.txt` | all 4,310 run_ids in order, so the plan can be diffed by hand |
