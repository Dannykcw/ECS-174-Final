# ECS 174 Project: Everything Relevant

Sources: Discussion 1 slides (ECS 174); TA email on grading (see *Grading Rubric*);
course announcement on submission (see *Final Submission*).

**Deadline: December 4, 11:59pm.**

## Overview

- Pick an idea based on course concepts that you’re excited about and make an ML based project
- Groups of 3-4, no exceptions
- You MUST do some sort of training
- Must go incrementally beyond the HW
  - e.g. HW has you train a GAN to generate images
  - You are NOT allowed to train a GAN on a new dataset (e.g. bedroom instead of cat)
  - But you can do other projects on GenAI (e.g. colorization, photo to art, etc) which might use a GAN but are different “enough”
- Check with Om before committing to an idea
- The project is for UNDERSTANDING, not to solve some open problem
- It matters that you made an effort to create something interesting; how well it performs doesn’t matter

## Getting Your Idea Approved

- Office hours are the place to clear your idea (not after class, since Om has ECS 240 right after)
- If you ask in OH, Om will tell you what grade he would give based on the current state of the proposal/report
- If you realize it’s too hard mid-quarter, talk to Om
  - You can probably reduce the scope or try out a new direction

## Deliverable 1: Proposal

- Submitted ~30-40% into the course
- Graded basically 100% or 0%
- Ideally you have already cleared your idea with Om

## Deliverable 2: Report

- 4 pages, CVPR workshop paper style
- More details to come at a later discussion
- **Superseded:** the official structure is in *Final Submission* below. The sketch
  that follows is the slides’ earlier version, kept for the framing it gives.
- Expected sections:
  1. **Intro**
  2. **Related Class Concepts**: what did we learn in class that is related to your project idea (cite the slides)
  3. **Experiments**: compare to class concepts and show if yours is better or worse
     - Doesn’t matter if you did worse as long as you’re honest about it
  4. **Limitations**: what still doesn’t work?

## Final Submission

Source: course announcement email ("Hi all"), screenshot read 2026-11-30. The screenshot is
cut off after item 6, so there may be further items — confirm against the original email.
The excerpt does not name the course; confirm it applies to 174.

**Deadline: December 4 at 11:59pm** (extended). Only one team member uploads, to Canvas, on
behalf of the team.

Submit **one ZIP** containing:

1. **Runnable code**
2. **A 4-minute presentation video** — slides with spoken narration
3. **A PDF report** — no more than **4 pages**, excluding references and large figures

### Required report structure

Structured like a research paper, in this order:

1. **Project Title and Team Members** — title at the top of page 1, full names of all team
   members directly below it
2. **Introduction** — the problem, why it matters, briefly what the project aims to do
3. **Related Work** — prior research on the same or closely related problems, summarized and
   cited, and how it informs the approach
4. **Method** — the approach, how it works, why it was chosen, with enough detail for a
   reader to follow the main steps
5. **Experiments and Results** — the dataset, how it was prepared, and how it was split for
   train/validation/test; experimental settings such as learning rate, batch size and number
   of epochs; citation of any existing code used, plus an explicit statement of what the team
   implemented or modified; results in appropriate metrics, with an explanation of what they
   show
6. **Team Member Contributions**

### Reconciling with the slides

Two differences from the *Deliverable 2* sketch above matter:

- **Related Work** means prior research, not only *Related Class Concepts*. Cite real papers
  on inpainting / image restoration, not just lecture slides. The class-concepts comparison
  still earns credit, but it belongs inside Method or Experiments.
- **Limitations** is no longer its own section. Hamed’s rubric still expects the "where the
  model struggled, and what accounts for it" analysis, so fold it into *Experiments and
  Results*.

### What this structure demands that we have not written down

- **Experimental settings** behind `checkpoints/unet_best.pt`: Adam at lr 1e-4, batch size
  16, 20 epochs, L1 loss, U-Net with `base=32`, 256px crops, seed 42. These are currently
  only readable off the cells of `notebooks/model.ipynb` and should be confirmed by a re-run
  that persists them.
- **An implemented-vs-reused statement.** Ours: the damage corpus (`scripts/make_damaged.py`),
  augmentation, dataset and audit code, and the splits. Standard/borrowed: the U-Net
  architecture, plus any baseline code such as OpenCV `inpaint`. This has to be explicit.
- **The video.** 4 minutes, slides with spoken narration — not started.
- **Runnable code** means the ZIP must stand on its own without the gigabytes under `data/`.
  The corpus regenerates from `data/splits/` plus the recipe and seed; make sure that path is
  documented in a README so a grader can actually run it.

## Grading Rubric

Source: email from Hamed (TA), Nov 2026, answering a question about the **ECS 271** final
project. The reply states the rubric is similar for both courses, with grading slightly
easier on 174 since undergrads are not expected to do heavy research.

- Graded primarily on **how well the project applies course concepts** and **how clearly
  the results are evaluated and explained**
- A novel method or state-of-the-art results are explicitly **not** required. A
  well-executed project of manageable scope is sufficient, as long as it goes meaningfully
  beyond the homework
- Aim for results that **generally improve on a simple baseline**. Falling short of the
  baseline in some cases is acceptable *if* you show where that happens and explain what
  might account for it
- The analysis should let a grader understand: what worked, where the model struggled, and
  what you learned
- Go beyond before-and-after examples. Supporting evidence can include:
  - **loss curves**, where they help explain training behavior
  - **failure cases**, to reveal limitations
  - **evaluation plots** showing how performance varies across examples or conditions
- Not all of these are required. Pick the ones that best support your conclusions and
  briefly explain what each one shows

### What the rubric implies for this project

- **Per-condition evaluation is our strongest fit and is nearly free.**
  `data/damaged/manifest.csv` already carries per-image severities for all seven damage
  types plus three source domains (wikiart, nga, kaggle). "L1 vs. damage severity" and a
  per-source breakdown directly answer "how performance varies across conditions".
- **The baseline has to be a real number.** The identity / do-nothing baseline is currently
  a hardcoded `0.0706` in a `plt.axhline` in `notebooks/model.ipynb`; it needs to be
  computed on the test split alongside the model.
- **Add one non-learned baseline.** OpenCV `inpaint` over the committed masks, or a
  median/bilateral filter, doubles as the comparison the report's *Related Class Concepts*
  and *Experiments* sections ask for.
- **Training must persist its metrics.** `history` currently lives only in notebook memory,
  so the 20-epoch run behind `checkpoints/unet_best.pt` left no loss curve. A re-run has to
  write history to disk before any curve can go in the report.
- **Report metrics beyond L1.** PSNR and SSIM on the test split, so the numbers support the
  visual claim.
- **Failure cases are unbuilt** and feed the report's *Limitations* section directly.

## AI Use Policy

- Codex/Claude/etc are fair game for the **implementation**
  - Om will grade you assuming you used it
- AI is **not** ok for the **writing**
  - Om would prefer a typo-riddled report with bad grammar over an “AI slop grenade”
  - Don’t submit an incomprehensible report
  - You probably won’t understand/remember what you wrote and will bomb the exam questions
- More reading:
  - <https://noslopgrenade.com/>
  - <https://medium.com/@TmlrOrg/asking-authors-about-their-own-papers-3d2e04e5dee0>

## Project Questions on the Exam

- Every year some students join a group and don’t contribute
- To address this, some exam questions will be based on your project proposal/report
  - If you don’t know what you did, this will have a MAJOR impact on your grade
  - The questions are easy enough that if you participated actively, they should be free points (80+% of students get all of them)
  - Getting 0 on all of them because you have no idea what you did will hurt your class grade badly
- Om writes the questions from what you turn in, so only write what you understand

## Related Logistics

- Office hours: fill out the form from the last slide to pick when OH are
- Contact Om on Discord (ping, don’t DM) for general questions; email omkhanga@ucdavis.edu for personal matters only
- Om handles all grading issues and regrades, even if the other TA grades the work
- Exam problems most likely come from examples used in discussion, and discussion can cover project reviews if you ask in advance on Discord
