# Notes / later

## Opt-in selfies (later)

Show a filter on its maker's own face, next to the test-photo previews. Matchups stay judged on the test photos
(fairness: compare filters, not faces).

- **Opt-in per submission:** a "Show my filter on my selfie" checkbox in the editor; the selfie is captured from the
  webcam there.
- **Consent:** "this is me and I'm OK with it being public" checkbox; a report button that hides it at once; the
  existing `hide` admin command.
- **Upload:** the browser already tracks the face, so it sends the selfie plus its 478 landmarks (no MediaPipe on the
  server). The server renders the filter on it with the same Python code as the test photos.
- **Deletion (not built yet):** delete the selfie and its renders when that day's voting closes (within 48 h, since
  voting runs until the end of the next day). A scheduled job; keep selfies out of the nightly backups and logs.
  **Don't promise deletion on the site until this exists.** Be honest that anything public can be screenshotted.

# Try it feature
- ~~option to try filters on the submitted list~~ **Done:** "Try it" on filter pages and every card; loads the filter
  into the editor on your face without touching your draft; "Edit a copy" makes it your draft (a remix).
