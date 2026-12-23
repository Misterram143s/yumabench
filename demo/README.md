# Demo

`yumabench-demo.mp4` is a 60-second walkthrough of the tool running.

What it shows, in order:

1. `python -m yumabench validate --snapshot fixtures/netuid-64.json` - the engine
   recomputing a live subnet and scoring itself against the numbers the chain published.
2. `python -m yumabench attack --snapshot fixtures/netuid-64.json` - the same engine
   with adversarial participants injected.
3. The HTML report that run wrote, scrolled from top to bottom.
4. What the numbers mean for mechanism design.

Every line of terminal output in the video is the tool actual stdout, captured by running
those commands. The report shown is the file those commands generated. Nothing is mocked up.

Reproduce it:

```bash
git clone https://github.com/Misterram143s/yumabench
cd yumabench
pip install -r requirements.txt
python -m yumabench demo --snapshot fixtures/netuid-64.json --out reports/
```
