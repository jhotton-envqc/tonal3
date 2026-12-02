from pathlib import Path
import struct

wav_file = Path(r"data/SR0_.wav")

with open(wav_file, "rb") as f:

    data = f.read()

pos = data.find(b"bkdk")

if pos == -1:
    print("Chunk bkdk introuvable.")
    raise SystemExit

size = struct.unpack(
    "<I",
    data[pos + 4:pos + 8]
)[0]

payload = data[
    pos + 8:
    pos + 8 + size
]

print("\n=== BKDK ===\n")

print(
    payload.decode(
        "ascii",
        errors="ignore"
    )
)