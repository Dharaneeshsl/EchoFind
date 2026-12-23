"""Download, verify, and extract the official FMA-Small data for EchoFind."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
from zipfile import ZipFile
from zlib import crc32

FMA_HOST = "https://os.unil.cloud.switch.ch/fma"
ARCHIVES = {
    "fma_small.zip": "ade154f733639d52e35e32f5593efe5be76c6d70",
    "fma_metadata.zip": "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
}
EXPECTED_TRACKS = 8000


def verify_archive(path, expected_digest):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha1").hexdigest()
    if digest != expected_digest:
        raise ValueError(f"Official checksum mismatch for {path}. Supply an intact archive.")


def get_archive(name, archive_dir, offline):
    path = archive_dir / name
    expected = ARCHIVES[name]
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Missing archive: {path}")
        partial = path.with_suffix(".zip.part")
        print(f"Downloading {name} to {partial}", flush=True)
        command = [
            "curl", "--fail", "--location", "--continue-at", "-", "--retry", "2",
            "--connect-timeout", "15", "--speed-limit", "1024", "--speed-time", "90",
            "--output", str(partial), f"{FMA_HOST}/{name}",
        ]
        result = subprocess.run(command, check=False)
        if result.returncode:
            raise RuntimeError(f"Could not download {name} (curl exit code {result.returncode}).")
        verify_archive(partial, expected)
        partial.replace(path)
    else:
        verify_archive(path, expected)
    print(f"Verified {name}", flush=True)
    return path


def track_matches(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    checksum = 0
    with path.open("rb") as audio:
        for chunk in iter(lambda: audio.read(256 * 1024), b""):
            checksum = crc32(chunk, checksum)
    return checksum == info.CRC


def extract_audio(source, destination):
    has_catalog = destination.exists()
    stage = destination if has_catalog else destination.parent / "fma-extract" / destination.name
    with ZipFile(source) as archive:
        tracks = {}
        for info in archive.infolist():
            relative = PurePosixPath(info.filename)
            if len(relative.parts) != 3 or relative.parts[0] != "fma_small":
                continue
            folder, filename = relative.parts[1:]
            if len(folder) != 3 or not folder.isascii() or not folder.isdecimal():
                continue
            if len(filename) != 10 or filename[:3] != folder or not filename.endswith(".mp3"):
                continue
            if not filename[:6].isascii() or not filename[:6].isdecimal():
                continue
            if filename in tracks:
                raise ValueError(f"Duplicate FMA track in archive: {filename}")
            tracks[filename] = (folder, info)
        if len(tracks) != EXPECTED_TRACKS:
            raise ValueError(f"Expected {EXPECTED_TRACKS} FMA-Small tracks, found {len(tracks)}.")
        if has_catalog:
            existing = {path.relative_to(stage) for path in stage.glob("[0-9][0-9][0-9]/*.mp3")}
            expected = {Path(folder, filename) for filename, (folder, _) in tracks.items()}
            if existing != expected:
                raise ValueError(f"{destination} contains a different track catalog. Select an empty output directory.")
        repaired = 0
        for completed, (filename, (folder, info)) in enumerate(tracks.items(), 1):
            target = stage / folder / filename
            partial = target.with_suffix(".mp3.partial")
            if not track_matches(target, info):
                if target.exists():
                    repaired += 1
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as audio, partial.open("wb") as output:
                    shutil.copyfileobj(audio, output)
                if os.name == "nt" and target.exists():
                    # The official ZIP can leave read-only files when extracted with tar.
                    target.chmod(stat.S_IWRITE)
                partial.replace(target)
            partial.unlink(missing_ok=True)
            if completed % 500 == 0:
                print(f"Prepared {completed:,}/{EXPECTED_TRACKS:,} audio tracks", flush=True)
    if not has_catalog:
        stage.rename(destination)
    if repaired:
        print(f"Repaired {repaired:,} tracks that failed archive integrity checks.", flush=True)


def extract_metadata(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the destination: a private temporary folder would pass its Windows permissions to the file.
    partial = destination.with_suffix(".csv.partial")
    with ZipFile(source) as archive:
        with archive.open("fma_metadata/tracks.csv") as tracks, partial.open("wb") as output:
            shutil.copyfileobj(tracks, output)
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/archives"))
    parser.add_argument("--audio-archive", type=Path, help="Use an existing fma_small.zip at this path.")
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--offline", action="store_true", help="Use ZIP files already in --archives.")
    args = parser.parse_args()
    try:
        args.archives.mkdir(parents=True, exist_ok=True)
        audio = args.audio_archive
        if audio is None:
            audio = get_archive("fma_small.zip", args.archives, args.offline)
        else:
            verify_archive(audio, ARCHIVES["fma_small.zip"])
            print(f"Verified {audio}", flush=True)
        metadata = get_archive("fma_metadata.zip", args.archives, args.offline)
        args.output.mkdir(parents=True, exist_ok=True)
        extract_audio(audio, args.output / "fma_small")
        extract_metadata(metadata, args.output / "fma_metadata" / "tracks.csv")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"FMA preparation failed: {error}\n")
    print(f"Prepared {EXPECTED_TRACKS:,} FMA-Small tracks and genre metadata in {args.output.resolve()}.")


if __name__ == "__main__":
    main()
