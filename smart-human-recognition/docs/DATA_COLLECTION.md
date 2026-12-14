# Data collection guide

Only collect data from people who have given informed consent (see ETHICS_AND_PRIVACY.md).
Use participant codes (P01, P02...) - never names - in file names and folders.

## 1. Activity recordings (Phase 7)

**What is saved:** only pose landmarks (numbers) in a CSV per clip. No video, no images.

### Plan

| Activity | Clips per person | Seconds per clip | Tips |
|---|---|---|---|
| sitting | 3-5 | 10-15 | different chairs; some partly behind a desk |
| standing | 3-5 | 10-15 | still and slightly shifting weight |
| walking | 3-5 | 8-12 | across the view, towards and away from the camera |
| running | 3-5 | 5-8 | jog on the spot or across a safe space |
| upstairs | 3-5 | 5-10 | a real staircase, camera showing the climb from the side |
| downstairs | 3-5 | 5-10 | same staircase and camera position |

Start near **50-100 windows per class**, then add more for the classes the confusion matrix mixes up.
Aim for **at least 5-8 participants** so the test set can contain people the model has never seen.
Vary clothing, lighting, camera angle and distance.

### Recording with the webcam

```bash
python scripts/collect_activity_data.py --participant P01 --session S1
```

Press `1`-`6` to choose the activity, `SPACE` to start/stop a clip, `q` to quit. Keep one person in view.

### Recording stairs (or anything else) on a phone

Record one activity per video, then convert:

```bash
python scripts/collect_activity_data.py --participant P03 --source videos/p03_up_1.mp4 --label upstairs
```

Delete the video afterwards unless your consent form allows keeping it.

### Check before training

Open `notebooks/03_explore_activity_data.ipynb`: seconds per person and activity, a skeleton, and which
features separate the classes.

### Why split by participant?

Neighbouring windows from the same clip are almost identical. If one goes to training and the next to
testing, the test score looks great but tells you nothing about new people. `train_activity.py` splits by
participant (`GroupShuffleSplit`), so this "dataset leakage" cannot happen.

## 2. Face evaluation photos (Phase 4)

Separate from enrolment photos. Put them in `data/face_eval/<person_code>/`:

* 5+ people (more is better), 5-20 photos each
* taken with **your** camera, in **your** room, at realistic distances and angles
* include harder cases: glasses on/off, side light, slight head turns

Then run `python scripts/evaluate_face_threshold.py`. Delete the folder when the evaluation is done.

## 3. Phone images (Phase 8)

Use a licensed public dataset (check the licence on Roboflow / Kaggle) or your own permitted images.
Annotate in YOLO format, keep a separate **test** split, and train with notebook 02.

## 4. Normal and staged behaviour (Phase 9)

Record (or run live) 10+ minutes of **normal** class behaviour to count false alerts per hour.
Stage each predefined behaviour a few times to check it is flagged. Write down every false alert and why.
