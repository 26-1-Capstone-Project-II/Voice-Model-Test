"""
tts_gcloud.py — Google Cloud Text-to-Speech 백엔드 (합성 오발음 생성기용, 엔진 이름 "gcloud")
==============================================================================================
make_synth_mispron.py 가 엔진 이름 gcloud 일 때 쓴다. 인터페이스는 prepare_loanword_tts 의 백엔드와 같고
(synth(text) → np.float32 mono 16kHz), 음성(화자)을 고를 수 있다: synth(text, voice=...).

준비(학습 서버, 사람이 한다 — 키는 리포에 두지 않는다)
  1. GCP 프로젝트에서 Cloud Text-to-Speech API 사용 설정, 서비스 계정 키(JSON) 발급
  2. 키를 리포 밖(예: ~/keys/gcloud-tts.json, chmod 600)에 두고
     export GOOGLE_APPLICATION_CREDENTIALS=~/keys/gcloud-tts.json
  3. pip install google-cloud-texttospeech
  4. 쓸 수 있는 한국어 음성 확인:  python tts_gcloud.py --list

음성 목록·말 빠르기·허용 등급은 configs/synth_mispron.json 의 engines.gcloud 에 둔다.
무료 사용량이 있는 Standard·WaveNet 등급만 허용한다(2026-12-03 결정). 다른 등급 음성을 주면 멈춘다.
보낸 글자 수는 등급별로 세어 summary.md·meta.json 에 남긴다(무료 한도와 대조).
목록에 없는 음성 이름을 주면 시작할 때 멈춘다(오타로 기본 음성 하나만 쓰는 사고 방지).
"""

import io
import sys
from collections import Counter

import numpy as np

SR = 16000


class GCloudBackend:
    def __init__(self, voices, speaking_rate=1.0, language_code="ko-KR", allowed_tiers=("Standard", "Wavenet")):
        check_tiers(voices, allowed_tiers)            # 라이브러리·키보다 먼저 (유료 등급 사고 방지)
        try:
            from google.cloud import texttospeech as tts
        except ImportError:
            raise SystemExit("❌ google-cloud-texttospeech 가 없다: pip install google-cloud-texttospeech")
        self.tts = tts
        self.chars = Counter()                          # 등급별 보낸 글자 수(무료 한도 확인용)
        self.client = tts.TextToSpeechClient()          # GOOGLE_APPLICATION_CREDENTIALS 를 읽는다
        self.language_code = language_code
        self.speaking_rate = float(speaking_rate)
        available = {v.name for v in self.client.list_voices(language_code=language_code).voices}
        missing = [v for v in voices if v not in available]
        if missing:
            raise SystemExit(f"❌ gcloud 에 없는 음성: {missing}\n   쓸 수 있는 {language_code} 음성: "
                             f"{', '.join(sorted(available))}")
        self.voices = list(voices)

    def synth(self, text, voice=None):
        import soundfile as sf
        tts = self.tts
        voice = voice or self.voices[0]
        self.chars[voice_tier(voice)] += len(text)
        resp = self.client.synthesize_speech(
            input=tts.SynthesisInput(text=text),
            voice=tts.VoiceSelectionParams(language_code=self.language_code, name=voice),
            audio_config=tts.AudioConfig(audio_encoding=tts.AudioEncoding.LINEAR16,
                                         sample_rate_hertz=SR, speaking_rate=self.speaking_rate))
        wav, sr = sf.read(io.BytesIO(resp.audio_content), dtype="float32")   # LINEAR16 은 WAV 헤더 포함
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
        return (0.95 * wav / peak if peak > 0 else wav).astype(np.float32)


def check_tiers(voices, allowed_tiers=("Standard", "Wavenet")):
    """허용 등급 밖의 음성이 있으면 SystemExit. 빈 목록도 멈춘다."""
    if not voices:
        raise SystemExit("❌ engines.gcloud.voices 가 비었다")
    bad = [v for v in voices if voice_tier(v) not in allowed_tiers]
    if bad:
        raise SystemExit(f"❌ 허용 등급({', '.join(allowed_tiers)}) 밖의 음성: {bad} — 무료 사용량이 있는 "
                         f"Standard·WaveNet 만 쓴다(configs/synth_mispron.json engines.gcloud.allowed_tiers)")


def voice_tier(name):
    """'ko-KR-Wavenet-A' → 'Wavenet', 'ko-KR-Standard-B' → 'Standard'."""
    parts = name.split("-")
    return parts[2] if len(parts) >= 4 else ""


def list_voices(language_code="ko-KR"):
    from google.cloud import texttospeech as tts
    for v in sorted(tts.TextToSpeechClient().list_voices(language_code=language_code).voices,
                    key=lambda v: v.name):
        print(v.name, tts.SsmlVoiceGender(v.ssml_gender).name, v.natural_sample_rate_hertz)


if __name__ == "__main__":
    if "--list" in sys.argv:
        list_voices()
    else:
        print(__doc__)
