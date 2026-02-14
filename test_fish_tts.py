"""Test Fish Audio S1 - Kurisu voice clone (Japanese only)."""
import asyncio
import httpx
import ormsgpack
from pathlib import Path

API_KEY = "44f404f8d2b0457a907ca7b4a0d45303"
API_URL = "https://api.fish.audio/v1/tts"

REF_AUDIO = Path("nanobot/skills/steins-gate/assets/voice/CRS_JP.wav")
REF_TEXT = "極端な管理社会全体主義まゆりがバナナを食べたいと思っても、今日がバナナを食べていい日でなければ食べることは許さ。"

TESTS = [
    ("casual", "まあ、別にあんたのことなんて心配してないけど。ただの科学的好奇心よ。"),
    ("tsundere", "バカね！そんなこと言ってないでしょ！勝手に変な解釈しないでくれる？"),
    ("science", "量子力学の観測問題と意識の関係性について、まだ解明されていない部分が多いの。"),
]

OUT_DIR = Path("fish_tts_samples")
OUT_DIR.mkdir(exist_ok=True)


async def synthesize(name: str, text: str) -> None:
    """Send TTS request with inline reference audio (msgpack format)."""
    ref_audio_bytes = REF_AUDIO.read_bytes()

    payload = {
        "text": text,
        "format": "mp3",
        "references": [
            {
                "audio": ref_audio_bytes,
                "text": REF_TEXT,
            }
        ],
        "temperature": 0.7,
        "top_p": 0.7,
        "chunk_length": 300,
    }

    body = ormsgpack.packb(payload)
    out_path = OUT_DIR / f"fish_{name}.mp3"

    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.post(
            API_URL,
            content=body,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/msgpack",
                "model": "s1",
            },
        )
        if r.status_code != 200:
            print(f"[FAIL] {name}: HTTP {r.status_code} - {r.text[:200]}")
            return

        out_path.write_bytes(r.content)
        size_kb = len(r.content) / 1024
        print(f"[OK]   {name}: {out_path} ({size_kb:.0f}KB)")


async def main():
    print(f"Reference audio: {REF_AUDIO} ({REF_AUDIO.stat().st_size / 1024:.0f}KB)")
    print(f"Model: S1\n")

    for name, text in TESTS:
        print(f"Generating: {name} ...")
        await synthesize(name, text)
    print("\nDone! Play with: afplay fish_tts_samples/fish_<name>.mp3")


asyncio.run(main())
