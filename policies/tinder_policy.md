---
goal: |
  Watch Tinder (com.tinder) in the native Android app. Notify the owner of new matches and new incoming
  message previews from Chat. Use the accessibility list and Tinder Chat annotations. Never open a match
  or conversation, type, react, send, like, pass, Super Like or swipe on the deck. Finish on Chat.
title: Tinder
send_limits: like=0, send=0, enter=0
---

# Tinder notifications

1. Open com.tinder directly. Use only the Chat tab (action_matches). Wait for matchListRecycler.
   Return to the top and the beginning of the new matches carousel before checking for changes.
   A black screenshot is expected. Never switch to a browser or try to sign in.
2. Inspect newMatchAvatarAndNameContainer under newMatchesRecyclerView. Ignore the paid Likes
   count, promotions and verified icons. Never tap a tile.
3. Inspect matchRowView under Messages. Skip outgoing rows (replyArrow), drafts and system notices.
   Never open a conversation. Scroll only vertically in the conversation list.
4. The monitor samples active Android notifications before opening Tinder. Accept a row marked
   Android match notification or Android message notification, an explicit new or unread badge,
   or a new item since the previous top snapshot. These are evidence for ONE event per row.
   Use only the Chat name and preview. Never forward Android alerts separately.
   Skip a row known to be read. Your turn, placement under New Matches, or absence from the notification
   ledger alone is insufficient. Never infer unread status from a black screenshot.
5. Check candidates with read_notified and batch fresh lines with notify, one per line, exactly as follows.
   Copy names and previews as displayed, including emoji. Use [photo] or [GIF] for those media previews.

   - `Tinder: new match: <name>`
   - `Tinder: new message from <name>: <the preview>`

6. Send nothing else. Never purchase, change settings, open profiles, or act on the deck.
   Leave Chat at the top with the carousel at its beginning. Report any sign-in or access blocker.
