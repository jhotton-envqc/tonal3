from pathlib import Path
import struct


wav_file = Path(r"data\SR0.wav")

with open(wav_file, "rb") as f:

    riff = f.read(12)

    while True:

        header = f.read(8)

        if len(header) < 8:
            break

        chunk_name, chunk_size = struct.unpack(
            "<4sI",
            header
        )

        chunk_name = chunk_name.decode(
            errors="replace"
        )

        print()
        print(
            f"Chunk: {chunk_name}"
        )
        print(
            f"Taille: {chunk_size}"
        )

        data = f.read(chunk_size)

        if chunk_name == "bkdk":

            print("\nASCII:\n")

            try:
                print(
                    data.decode(
                        "latin1",
                        errors="replace"
                    )
                )
            except Exception:
                pass

            print("\nHEX:\n")
            print(
                data[:200].hex(" ")
            )

        if chunk_size % 2:
            f.read(1)