from pathlib import Path
import struct
import numpy as np
from scipy.io import wavfile


WAV_FILE = r".\data\SR0.wav"


def write_line(f, txt=""):
    print(txt)
    f.write(txt + "\n")


def read_chunks(wav_path):

    chunks = []

    with open(wav_path, "rb") as fp:

        fp.read(12)

        while True:

            header = fp.read(8)

            if len(header) < 8:
                break

            chunk_id = header[:4].decode(
                "latin1",
                errors="replace"
            )

            chunk_size = struct.unpack(
                "<I",
                header[4:]
            )[0]

            chunks.append(
                {
                    "id": chunk_id,
                    "size": chunk_size,
                    "offset": fp.tell(),
                }
            )

            fp.seek(chunk_size, 1)

            if chunk_size % 2:
                fp.seek(1, 1)

    return chunks


def extract_chunk(wav_path, target):

    target = target.lower()

    with open(wav_path, "rb") as fp:

        fp.read(12)

        while True:

            header = fp.read(8)

            if len(header) < 8:
                return None

            chunk_id = header[:4].decode(
                "latin1",
                errors="replace"
            )

            chunk_size = struct.unpack(
                "<I",
                header[4:]
            )[0]

            data = fp.read(chunk_size)

            if chunk_size % 2:
                fp.read(1)

            if chunk_id.lower() == target:
                return data


def safe_ascii(data):

    chars = []

    for b in data:

        if 32 <= b <= 126:
            chars.append(chr(b))
        else:
            chars.append(".")

    return "".join(chars)


def dump_chunk(report, wav_path, chunk_name):

    write_line(report)
    write_line(report, "=" * 80)
    write_line(report, f"{chunk_name} CHUNK")
    write_line(report, "=" * 80)

    chunk = extract_chunk(
        wav_path,
        chunk_name
    )

    if chunk is None:

        write_line(
            report,
            f"{chunk_name} chunk not found"
        )

        return

    write_line(
        report,
        f"Size : {len(chunk)} bytes"
    )

    # --------------------------------------------------
    # ASCII VIEW
    # --------------------------------------------------

    write_line(report)
    write_line(report, "ASCII VIEW")
    write_line(report, "-" * 40)

    ascii_text = safe_ascii(chunk)

    write_line(
        report,
        ascii_text
    )

    # --------------------------------------------------
    # PARSED STRINGS
    # --------------------------------------------------

    write_line(report)
    write_line(report, "PARSED STRINGS")
    write_line(report, "-" * 40)

    found_string = False

    for i, part in enumerate(chunk.split(b"\x00")):

        if not part:
            continue

        try:

            text = part.decode(
                "latin1",
                errors="ignore"
            ).strip()

            if text:

                found_string = True

                write_line(
                    report,
                    f"[{i}] {text}"
                )

        except Exception:
            pass

    if not found_string:

        write_line(
            report,
            "No strings found"
        )

    # --------------------------------------------------
    # UTF8 VIEW
    # --------------------------------------------------

    write_line(report)
    write_line(report, "UTF8 VIEW")
    write_line(report, "-" * 40)

    try:

        text = chunk.decode(
            "utf-8",
            errors="replace"
        )

        write_line(
            report,
            text
        )

    except Exception as e:

        write_line(
            report,
            f"Decode error : {e}"
        )

    # --------------------------------------------------
    # HEX VIEW
    # --------------------------------------------------

    write_line(report)
    write_line(report, "HEX VIEW")
    write_line(report, "-" * 40)

    for i in range(
        0,
        len(chunk),
        16
    ):

        row = chunk[i:i + 16]

        hexs = " ".join(
            f"{b:02X}"
            for b in row
        )

        ascii_row = "".join(
            chr(b)
            if 32 <= b <= 126
            else "."
            for b in row
        )

        write_line(
            report,
            f"{i:04X}: "
            f"{hexs:<47} "
            f"{ascii_row}"
        )


def main():

    wav_path = Path(WAV_FILE)

    output_file = wav_path.with_name(
        "wav_diagnostic_report.txt"
    )

    sample_rate, signal = wavfile.read(
        wav_path
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as report:

        write_line(report, "=" * 80)
        write_line(report, "WAV DIAGNOSTIC REPORT")
        write_line(report, "=" * 80)

        write_line(report)
        write_line(report, f"File: {wav_path.name}")
        write_line(report, f"Sample rate : {sample_rate}")
        write_line(report, f"dtype       : {signal.dtype}")
        write_line(report, f"Shape       : {signal.shape}")

        duration = len(signal) / sample_rate

        write_line(
            report,
            f"Duration    : {duration:.2f} s"
        )

        write_line(report)
        write_line(report, "=" * 80)
        write_line(report, "RAW SIGNAL")
        write_line(report, "=" * 80)

        sig = signal.astype(np.float64)

        if signal.ndim > 1:
            sig = sig[:, 0]

        write_line(
            report,
            f"Min      : {sig.min():.0f}"
        )

        write_line(
            report,
            f"Max      : {sig.max():.0f}"
        )

        write_line(
            report,
            f"Mean     : {sig.mean():.6f}"
        )

        write_line(
            report,
            f"Std      : {sig.std():.6f}"
        )

        absmax = np.max(
            np.abs(sig)
        )

        write_line(
            report,
            f"Abs Max  : {absmax:.0f}"
        )

        rms = np.sqrt(
            np.mean(sig ** 2)
        )

        write_line(
            report,
            f"RMS      : {rms:.6f}"
        )

        rms_fs = rms / (2 ** 23)

        write_line(
            report,
            f"RMS FS   : {rms_fs:.8f}"
        )

        if rms_fs > 0:

            write_line(
                report,
                f"20log10(RMS_FS) : "
                f"{20*np.log10(rms_fs):.3f} dBFS"
            )

        peak_fs = absmax / (2 ** 23)

        if rms_fs > 0:

            crest_factor = (
                peak_fs / rms_fs
            )

            write_line(
                report,
                f"Crest factor : "
                f"{20*np.log10(crest_factor):.3f} dB"
            )

        write_line(report)
        write_line(report, "=" * 80)
        write_line(report, "CHUNKS")
        write_line(report, "=" * 80)

        chunks = read_chunks(
            wav_path
        )

        for c in chunks:

            write_line(
                report,
                f"{c['id']:8s}"
                f" size={c['size']:10d}"
                f" offset={c['offset']}"
            )

        dump_chunk(
            report,
            wav_path,
            "bkdk"
        )

        dump_chunk(
            report,
            wav_path,
            "bkEx"
        )

        write_line(report)
        write_line(report, "=" * 80)
        write_line(report, "HISTOGRAM")
        write_line(report, "=" * 80)

        hist, bins = np.histogram(
            sig,
            bins=20
        )

        for h, b1, b2 in zip(
            hist,
            bins[:-1],
            bins[1:]
        ):

            write_line(
                report,
                f"{b1:12.0f}"
                f" -> "
                f"{b2:12.0f}"
                f" : {h}"
            )

    print()
    print("Rapport généré :")
    print(output_file)


if __name__ == "__main__":
    main()