import os
import re
import sys
import tempfile
import torch
from pydub import AudioSegment
from TTS.api import TTS

# Auto-accept Coqui CPML license in CI environments
os.environ["COQUI_TOS_AGREED"] = "1"

def split_hindi_sentences(text, max_chars=22000):
    # Split on Hindi poorna viram (।), question mark, exclamation, or newlines
    raw_sentences = re.split(r'(?<=[।?!\n])\s+', text.strip())
    chunks = []
    for sentence in raw_sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # Further split overly long sentences on commas if needed
        if len(sentence) <= max_chars:
            chunks.append(sentence)
        else:
            sub_parts = re.split(r'(?<=,)\s+', sentence)
            current = ""
            for part in sub_parts:
                if len(current) + len(part) <= max_chars:
                    current = f"{current} {part}".strip()
                else:
                    if current:
                        chunks.append(current)
                    current = part
            if current:
                chunks.append(current)
    return chunks

def main():
    script_path = sys.argv[1] if len(sys.argv) > 1 else "script.txt"
    speaker_wav = sys.argv[2] if len(sys.argv) > 2 else "ramlala-tambu-mein-the-short-gj-3-dse.wav"
    output_wav = sys.argv[3] if len(sys.argv) > 3 else "final_hindi_audio.wav"

    with open(script_path, "r", encoding="utf-8") as f:
        full_text = f.read()

    chunks = split_hindi_sentences(full_text)
    print(f"Total Hindi chunks to synthesize: {len(chunks)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    combined_audio = AudioSegment.empty()
    pause = AudioSegment.silent(duration=250)  # 250ms natural pause between sentences

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, chunk in enumerate(chunks, start=1):
            print(f"[{idx}/{len(chunks)}] Generating: {chunk[:50]}...")
            chunk_path = os.path.join(tmpdir, f"chunk_{idx}.wav")
            tts.tts_to_file(
                text=chunk,
                speaker_wav=speaker_wav,
                language="hi",
                file_path=chunk_path
            )
            segment = AudioSegment.from_wav(chunk_path)
            combined_audio += segment + pause

    combined_audio.export(output_wav, format="wav")
    duration_sec = len(combined_audio) / 1000.0
    print(f"Done! Saved '{output_wav}' ({duration_sec:.1f} seconds)")

if __name__ == "__main__":
    main()
  
