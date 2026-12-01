# B5 jobs for SCC (steps A–D): instructions to paste into the SCC session

Patch 21 = local commit 024c7cf (md5 of the .patch: f16f7045). It adds three new files and changes nothing existing:
experiments/b5_head_patch.py, b5_knockout.py, b5_tip_probe.py. All three were smoke-tested locally on qwen3vl-2b with
stand-in assets. The knockout wrapper self-check passed.

Apply in /projectnb/bu-mlb/vishnuav/deixis_wt, after reading it; do not commit:
`echo '<b64>' | base64 -d | gunzip | git apply`. The base64 is in
C:\Users\VISHNU~1\AppData\Local\Temp\claude\b469aaf3fff189e4\2d5ea478-488f-48ae-a6be-4e77cabaadc3\scratchpad\p21.b64.
Alternatively, push and pull this commit.

Common settings: the same --kang_obj_dir / --hand_dir / --exclude_hands as the region-patch photo job 9023078;
--out results_gesture; -p 0 (never negative); 48G; 1 GPU (A40/L40S class); model qwen3vl-8b unless stated.

## Step A + B: head patching
1. hp_photo_pre: `b5_head_patch.py --cue photo --positions prefix --scene_start 100 --scene_end 300 --max_pairs 60 --layers 12-30` (h_rt 16h)
2. hp_photo_aft: the same with `--positions after_image` (h_rt 16h)
3. hp_arrow_pre: `--cue arrow --positions prefix`, otherwise as in 1 (h_rt 16h)

## Step C: attention knockout
4. ko_photo: `b5_knockout.py --cue photo --scene_start 100 --scene_end 300 --max_pairs 80` (h_rt 8h). The log must print
   "knockout self-check ok".
5. ko_arrow: `--cue arrow`, otherwise as in 4.
6. ko_photo_7b: `--model qwen25vl-7b --cue photo`, otherwise as in 4. The windows rescale to 28 layers automatically.

## Step D: fingertip-token probe
7. tp_photo: `b5_tip_probe.py --cue photo --scene_start 100 --scene_end 300 --max_pairs 400` (h_rt 4h)
8. tp_cartoon and 9. tp_arrow: the same with the other cue.

## Step B': gaze-head discovery (third-party code: github.com/rohitgandikota/gaze-heads)
10. In /projectnb/bu-mlb/vishnuav/external/:
    - `git clone https://github.com/rohitgandikota/gaze-heads`
    - read 01_discover_gaze_heads.py and gaze_heads/*.py
    - `python download_data.py` (HF dataset baulab/openai-comic-strips; needs the `datasets` package)
    - GPU job (h_rt 2h): `python 01_discover_gaze_heads.py --device cuda:0 --n-samples 500`. The default model is
      Qwen/Qwen3-VL-8B-Instruct, the same as ours. Output: logs/gaze_discovery/gaze_head_ranking.json.
    - Do NOT run scripts 03–05: they call an Anthropic API judge.

Report back: the job IDs, and each printed summary table when the job finishes.
