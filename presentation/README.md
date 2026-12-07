# In-class talk

The talk for the in-class presentation (9 December 2026). It is in Korean and is one HTML file that works offline.

| file | content |
|---|---|
| [`agentfail-talk-ko.html`](agentfail-talk-ko.html) | the talk: 8 slides, fonts embedded, no network needed |
| [`agentfail-talk-ko.pdf`](agentfail-talk-ko.pdf) | the same slides, one per page; the demo slide shows its finished state |

## Presenting

Download the HTML file (GitHub shows its source, not the page) and open it in Chrome or Edge.

| key | action |
|---|---|
| → Space PageDown, or a click on the right | next |
| ← PageUp, or a click on the left quarter | back |
| Home / End | first / last slide |
| F | fullscreen |
| R | restart the demo |

`#7` at the end of the URL opens slide 7. Ctrl+P prints one slide per page.

## The demo slide

Slide 7 replays run `nebius_sweagent:train-00003-of-00012:6504`, the run that
`python -m agentfail replay --pick caught` shows, together with the monitor's decisions.
Space starts the replay, which takes about 14 s. Space again jumps to the end, and the next Space moves on.

- The agent's 45 logged steps print one per line.
- After steps 5 and 10 the failure probability is under the threshold, so the run goes on.
- After step 15 it is 0.98 against a threshold of 0.97, and the monitor stops the run.
- The other 30 steps show dimmed: the same failing edit, again and again.
- The whole run used 610,252 tokens. Stopping at step 15 uses 71,381, which saves 88%.

The scores are out-of-fold: the model that scored this run never trained on its repository. The thresholds come
from the calibration half that the run's repository is not in. Tokens are the study's estimate (4 characters per token).

## Rebuilding

The page is built from `src/`:

- `deck/`: the slides.
- `demo.html`: the demo slide.
- `shell.css` and `shell.js`: navigation and the replay.
- `demo_6504.json`: the replayed run.

```powershell
python presentation/dump_demo.py                 # src/demo_6504.json from the study's tables (full data needed)
python presentation/build.py --fonts <folder>    # agentfail-talk-ko.html
```

`build.py` subsets the fonts and embeds them. The folder must hold these four files from Google Fonts
(SIL Open Font License 1.1):

- `NotoSansKR-VF.ttf`
- `Sora-VF.ttf`
- `DMMono-Regular.ttf`
- `DMMono-Medium.ttf`

The default folder is `presentation/fonts/`, which git ignores. The script needs `fonttools`, which comes with
matplotlib. The same sources give a byte-identical file.
