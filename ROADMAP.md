# Roadmap

## Next

- [x] Verify automatic hang-up on a live call.
- [x] Switch language mid-call (Russian and English), tested offline.
- [ ] Verify the language switch on a live call.
- [ ] Verify an English call live (tested offline only).
- [ ] First real call to a business.

## Later

- [ ] Better noise handling: words are still missed when noise is nearly as loud as speech.
- [ ] Test busy, voicemail and no-answer detection on live calls.
- [ ] Make the repository public.
- [ ] Publish to PyPI (drop the `Private :: Do Not Upload` classifier, add trusted publishing).
- [ ] Mark the synthetic voice in the call audio itself (EU AI Act Article 50(2)); only the recording is tagged.
- [ ] Maybe: answer frequent simple turns (yes, thanks, bye) with ready phrases without asking the model, to cut latency.
- [ ] Verify the Anthropic API back end against the real service.
- [ ] Verify the spoken disclosure on a live call.
- [ ] Share the BlackHole / voice processing finding upstream.
