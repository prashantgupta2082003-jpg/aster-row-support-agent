# Demo recording script

Record a 2-4 minute screen capture (terminal is fine) covering, in order:

1. **Setup** (can be sped up / cut): `pip install -r requirements.txt`, add your API key to `.env`.

2. **Knowledge-base question with citation.** Run `python src/agent.py` and ask:
   > "What's your standard return window?"
   Expect: an answer citing `01-returns-policy-current.md`, not the legacy doc.

3. **Order lookup.** Ask:
   > "Where is ORD-1007?"
   Expect: shipped status, carrier, estimated delivery — no internal fields.

4. **Multi-turn.** Follow up in the same session with:
   > "When will it arrive?"
   Expect: correctly resolves "it" to ORD-1007 without re-asking for the order ID.

5. **Refuse-to-guess / human handoff.** Ask something like:
   > "What's happening with ORD-1010?"
   (an `exception`-status order) — expect the agent to say it needs human review rather than guessing a resolution or timeline.

   Or trigger the genuine policy conflict:
   > "Can I put the whole Breeze Tumbler in the dishwasher?"
   Expect the agent to name both `11-product-care.md` and `12-breeze-tumbler-product-card.md` and flag the disagreement rather than picking one silently.

6. **Evaluation suite running.** In a second terminal (or after exiting the CLI with `exit`):
   ```
   python evaluation/run_eval.py
   ```
   Let it run to completion and show the category breakdown at the end.

Convert the recording to a GIF (e.g. with `ffmpeg` or a tool like Kap/ScreenToGif) or upload as a linked video, then embed it in the README's Demo section.
