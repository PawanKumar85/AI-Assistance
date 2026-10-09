# HLS streaming primer

HLS (HTTP Live Streaming) delivers live video as a playlist (an .m3u8 file) that lists short video segments, usually
2 to 10 seconds each. The player downloads the playlist again every few seconds to find new segments.

## Master and media playlists

A master playlist lists the quality levels (variants), each with its bandwidth and resolution. Each variant has its
own media playlist that lists the actual segments. A player picks a variant that fits its bandwidth and can switch.

## Media sequence

Every segment has a media sequence number. In a live stream the number keeps going up as new segments are added.
If the media sequence stays the same for more than three target durations, the stream is probably stalled: the
encoder, the ingest or the packager stopped producing segments.

## Common failures

- HTTP 404 on the playlist: the stream path is missing on the origin, usually because the encoder stopped pushing.
- Stale segments: the newest segment is much older than the target duration, so viewers see a frozen picture.
- Discontinuity: an encoder restart or source switch, often a visible hiccup for viewers.
- Slow delivery: segments take longer to download than they last, so full-quality viewers buffer.

## Failover

A channel usually has a main input and a backup input. When the main input fails, the origin switches to the backup
so viewers keep watching. A backup that fails while the main is fine is a standby problem, not an outage.
