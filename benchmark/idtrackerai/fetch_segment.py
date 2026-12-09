"""Downloads a later segment of each video of the idtracker.ai benchmark (Torrents et al., eLife 2025), for testing on
frames that were not used during development. fetch.py downloads the first part of each video; this script reads the
video's OpenDML index with HTTP range requests and downloads only the frames of a segment that starts at a keyframe
at a given fraction of the video (by default the middle). The frames are written, unchanged, into a new AVI file.

Usage: python fetch_segment.py DATA_DIR [--fraction 0.5] [--megabytes 1200] [drosophila_10 ...]    (requires curl)

DATA_DIR/NAME/ must already hold what fetch.py downloads (the ground truth covers the whole video). The segment is
written to DATA_DIR/NAME/video_segment.avi, and its first frame (counted from 0 in the full video) to
DATA_DIR/NAME/video_segment.json; prepare.py --segment uses both.
"""
import html, json, os, re, struct, subprocess, sys, tempfile, urllib.request

ROOT = "1kAB2CDMmgoMtgFQ_q1e8Y4jhIdbxKhUv"
arguments = sys.argv[1:]
options = {"--fraction": 0.5, "--megabytes": 1200}
for key in options:
    if key in arguments:
        k = arguments.index(key)
        options[key] = float(arguments[k + 1])
        del arguments[k:k + 2]
data, selection = arguments[0], set(arguments[1:])


def folder(file_id):
    page = urllib.request.urlopen(f"https://drive.google.com/embeddedfolderview?id={file_id}").read().decode()
    return {html.unescape(n): i for i, n in re.findall(r'<div class="flip-entry" id="entry-([^"]+)".*?<div class="flip-entry-title">(.*?)</div>', page, re.S)}


def fetch(file_id, first, last, path=None):
    """Bytes first..last (inclusive) of a file, in memory or written to path."""
    target = path or tempfile.mktemp()
    subprocess.run(["curl", "-sfL", "--retry", "5", "-r", f"{first}-{last}", "-o", target,
                    f"https://drive.usercontent.google.com/download?id={file_id}&confirm=t"], check=True)
    if os.path.getsize(target) < 100_000 and b"Quota exceeded" in open(target, "rb").read():
        os.remove(target)
        raise RuntimeError("quota exceeded (try again later)")
    if os.path.getsize(target) != last - first + 1:
        raise RuntimeError(f"expected {last - first + 1} bytes, got {os.path.getsize(target)}")
    if path:
        return None
    content = open(target, "rb").read()
    os.remove(target)
    return content


def header(file_id):
    """The AVI header up to the start of the first movi list, with the offset of the super index chunk."""
    head = fetch(file_id, 0, 262_143)
    chunks, offset = {}, 12
    while offset + 12 <= len(head):
        tag, size = head[offset:offset + 4], struct.unpack("<I", head[offset + 4:offset + 8])[0]
        if tag == b"LIST" and head[offset + 8:offset + 12] in (b"hdrl", b"strl"):
            offset += 12	# descend into the list
            continue
        if tag == b"LIST" and head[offset + 8:offset + 12] == b"movi":
            chunks[b"movi"], chunks[b"idx1"] = offset + 8, offset + 8 + size	# where an AVI 1.0 index would follow
            return head[:offset + 12], chunks
        chunks.setdefault(tag, offset)
        offset += 8 + size + (size & 1)
    raise RuntimeError("no movi list in the first 256 KB")


def frame_index(file_id, head, chunks):
    """(offset of the frame's data, size, keyframe) for every frame, from the OpenDML super index and its
    standard index chunks, or from the AVI 1.0 index at the end of the file."""
    if b"indx" not in chunks:
        o = chunks[b"idx1"]
        tag, size = struct.unpack("<4sI", fetch(file_id, o, o + 7))
        assert tag == b"idx1", "no index"
        index = fetch(file_id, o + 8, o + 7 + size)
        entries = [struct.unpack("<4sIII", index[k:k + 16]) for k in range(0, size, 16)]
        entries = [(offset, length, bool(flags & 0x10)) for tag, flags, offset, length in entries if tag[2:] in (b"dc", b"db")]
        relative = entries[0][0] < chunks[b"movi"]	# offsets are counted from the movi list or from the file's start
        return [(offset + (chunks[b"movi"] if relative else 0) + 8, length, key) for offset, length, key in entries]
    o = chunks[b"indx"]
    longs, subtype, kind, entries = struct.unpack("<HBBI", head[o + 8:o + 16])
    assert kind == 0 and longs == 4, "not an OpenDML super index"
    frames = []
    for e in range(entries):
        chunk, size, duration = struct.unpack("<QII", head[o + 32 + 16 * e:o + 48 + 16 * e])
        index = fetch(file_id, chunk, chunk + size - 1)
        n, base = struct.unpack("<I", index[12:16])[0], struct.unpack("<Q", index[20:28])[0]
        assert n == duration, "index entries and duration differ"
        for k in range(n):
            relative, length = struct.unpack("<II", index[32 + 8 * k:40 + 8 * k])
            frames.append((base + relative, length & 0x7FFFFFFF, not length & 0x80000000))
    return frames


top = folder(ROOT)
videos, sessions = folder(top["videos"]), folder(top["tracked_sessions"])
for session in sorted(sessions):
    name = session.replace("session_", "")
    target = os.path.join(data, name)
    if (selection and name not in selection) or not os.path.exists(os.path.join(target, "validated.npy")):
        continue
    if os.path.exists(os.path.join(target, "video_segment.json")):
        print(name, "exists", flush=True)
        continue
    try:
        file_id = videos[name + ".avi"]
        head, chunks = header(file_id)
        frames = frame_index(file_id, head, chunks)
        start = int(len(frames) * options["--fraction"])
        while not frames[start][2]:
            start += 1
        end, budget = start, options["--megabytes"] * 1_000_000
        while end < len(frames) and frames[end][0] + frames[end][1] - frames[start][0] <= budget:
            end += 1
        raw = os.path.join(target, "video_segment.part")
        first, last = frames[start][0] - 8, frames[end - 1][0] + frames[end - 1][1] - 1
        fetch(file_id, first, last, raw)
        # A new AVI: the original header (its super index renamed to JUNK, since its offsets no longer apply), then the
        # frames' chunks copied unchanged; prepare.py rewrites it as a clean file with ffmpeg
        head = bytearray(head)
        if b"indx" in chunks:
            head[chunks[b"indx"]:chunks[b"indx"] + 4] = b"JUNK"
        with open(raw, "rb") as source, open(os.path.join(target, "video_segment.avi"), "wb") as out:
            out.write(head)
            for offset, size, _ in frames[start:end]:
                source.seek(offset - 8 - first)
                chunk = source.read(8 + size)
                assert chunk[:2] == b"00" and struct.unpack("<I", chunk[4:8])[0] == size, f"frame chunk not found at {offset}"
                out.write(chunk + b"\0" * (size & 1))
        os.remove(raw)
        json.dump({"start": start, "frames": end - start, "videoFrames": len(frames), "fraction": options["--fraction"]},
                  open(os.path.join(target, "video_segment.json"), "w"), indent=1)
        print(name, f"frames {start}-{end - 1} of {len(frames)}, {(last - first + 1) / 1e6:.0f} MB", flush=True)
    except Exception as e:
        print(name, "failed:", e, flush=True)
