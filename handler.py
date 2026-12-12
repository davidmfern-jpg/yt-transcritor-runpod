# -*- coding: utf-8 -*-
"""
Worker RunPod Serverless: recebe um áudio (URL ou base64), transcreve com Whisper large-v3,
separa oradores com pyannote e devolve o texto no formato  [hh:mm:ss] Orador N: texto
"""
import base64
import json
import os
import subprocess
import tempfile
import time
import traceback
import urllib.request

import numpy as np
import runpod

WHISPER_DIR = os.environ.get("WHISPER_DIR", "/models")
MODELOS_WHISPER = {"turbo": "large-v3-turbo", "v3": "large-v3"}

# se houver um volume de rede, guarda lá a cache do pyannote (evita descarregar de cada vez)
if os.path.isdir("/runpod-volume"):
    os.environ.setdefault("HF_HOME", "/runpod-volume/hf")

_carregados = {}   # nome -> (modelo, motor, extra)
_pipe = None
_pipe_nome = ""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def carregar_whisper(qual="turbo"):
    nome = MODELOS_WHISPER.get(qual, "large-v3-turbo")
    if nome in _carregados:
        return _carregados[nome]
    from faster_whisper import WhisperModel
    log("A carregar o Whisper", nome)
    pasta = os.path.join(WHISPER_DIR, nome)
    origem = pasta if os.path.isdir(pasta) else nome   # sem pasta: descarrega
    modelo = WhisperModel(origem, device="cuda", compute_type="float16")
    try:
        from faster_whisper import BatchedInferencePipeline
        motor, extra = BatchedInferencePipeline(model=modelo), {"batch_size": 16}
    except Exception:
        motor, extra = modelo, {}
    _carregados[nome] = (modelo, motor, extra)
    return _carregados[nome]


def carregar_pyannote(token=""):
    """Devolve o pipeline de oradores, ou None se não houver token / falhar."""
    global _pipe, _pipe_nome
    if _pipe is not None:
        return _pipe
    HF_TOKEN = os.environ.get("HF_TOKEN") or token
    if not HF_TOKEN:
        log("Sem HF_TOKEN: transcrição sem oradores")
        return None
    import torch
    from pyannote.audio import Pipeline
    log("A carregar o modelo de oradores")
    for nome in ("pyannote/speaker-diarization-community-1", "pyannote/speaker-diarization-3.1"):
        try:
            try:
                p = Pipeline.from_pretrained(nome, token=HF_TOKEN)
            except TypeError:
                p = Pipeline.from_pretrained(nome, use_auth_token=HF_TOKEN)
            if p is not None:
                p.to(torch.device("cuda"))
                _pipe, _pipe_nome = p, nome
                log("pyannote:", nome)
                return p
        except Exception as e:
            log("Falhou", nome, "->", repr(e)[:300])
    return None


# ---------------------------------------------------------------- junção texto + oradores
def hms(s):
    s = int(max(0, s))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def orador_de(t0, t1, turnos):
    melhor, sobre = None, 0.0
    for a, b, spk in turnos:
        if b < t0:
            continue
        if a > t1:
            break
        o = min(b, t1) - max(a, t0)
        if o > sobre:
            melhor, sobre = spk, o
    if melhor is None and turnos:
        m = (t0 + t1) / 2
        melhor = min(turnos, key=lambda x: min(abs(x[0] - m), abs(x[1] - m)))[2]
    return melhor


def juntar(whisper, turnos):
    turnos = sorted(turnos or [], key=lambda x: x[0])
    blocos = []
    for seg in whisper["segmentos"]:
        palavras = seg.get("words") or []
        if not turnos:
            blocos.append((seg["start"], None, seg["text"]))
            continue
        if not palavras:
            blocos.append((seg["start"], orador_de(seg["start"], seg["end"], turnos), seg["text"]))
            continue
        atual, ini, buf = None, None, []
        for a, b, w in palavras:
            spk = orador_de(a, b, turnos)
            if spk != atual and buf:
                blocos.append((ini, atual, "".join(buf).strip()))
                buf = []
            if not buf:
                ini, atual = a, spk
            buf.append(w)
        if buf:
            blocos.append((ini, atual, "".join(buf).strip()))
    nomes, linhas = {}, []
    for ini, spk, txt in blocos:
        if not txt:
            continue
        if spk is None:
            linhas.append(f"[{hms(ini)}] {txt}")
        else:
            if spk not in nomes:
                nomes[spk] = f"Orador {len(nomes) + 1}"
            linhas.append(f"[{hms(ini)}] {nomes[spk]}: {txt}")
    return linhas, len(nomes)


# ---------------------------------------------------------------- trabalho
def obter_audio(inp, pasta):
    destino = os.path.join(pasta, "entrada")
    if inp.get("audio_url"):
        req = urllib.request.Request(inp["audio_url"], headers={"User-Agent": "yt-transcritor"})
        with urllib.request.urlopen(req, timeout=300) as r, open(destino, "wb") as f:
            while True:
                bloco = r.read(1 << 20)
                if not bloco:
                    break
                f.write(bloco)
    elif inp.get("audio_b64"):
        with open(destino, "wb") as f:
            f.write(base64.b64decode(inp["audio_b64"]))
    else:
        raise ValueError("Falta audio_url ou audio_b64")
    return destino


def transcrever(audio, lingua, qual="turbo"):
    _whisper, _motor, _extra = carregar_whisper(qual)
    opts = dict(language=lingua or None, word_timestamps=True, vad_filter=True,
                beam_size=5, condition_on_previous_text=False)

    def correr(m, kw):
        o = dict(opts, **kw)
        try:
            segs, info = m.transcribe(audio, **o)
        except TypeError as e:
            if "condition_on_previous_text" not in str(e):
                raise
            o.pop("condition_on_previous_text")
            segs, info = m.transcribe(audio, **o)
        d = {"lingua": info.language, "duracao": info.duration, "segmentos": []}
        for s in segs:
            d["segmentos"].append({
                "start": s.start, "end": s.end, "text": s.text.strip(),
                "words": [[w.start, w.end, w.word] for w in (s.words or [])]})
        return d

    try:
        return correr(_motor, _extra)
    except Exception as e:
        if _motor is _whisper:
            raise
        log("modo batch falhou, a repetir em modo normal:", repr(e)[:200])
        return correr(_whisper, {})


def diarizar(audio, token=""):
    import torch
    pipe = carregar_pyannote(token)
    if pipe is None:
        return None
    res = pipe({"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000})
    ann = (getattr(res, "exclusive_speaker_diarization", None)
           or getattr(res, "speaker_diarization", None) or res)
    turnos = []
    if hasattr(ann, "itertracks"):
        for turno, _, spk in ann.itertracks(yield_label=True):
            turnos.append([turno.start, turno.end, str(spk)])
    else:
        for turno, spk in ann:
            turnos.append([turno.start, turno.end, str(spk)])
    return turnos


def nome_gpu():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return ""


def guardar_resultado(inp, res):
    """Grava o resultado no armazenamento do utilizador (se ele mandou um link de escrita).
    Assim, se o PC se desligar, o resultado não se perde ao fim dos 30 min do RunPod."""
    url = inp.get("result_put_url")
    if not url:
        return res
    try:
        dados = json.dumps(res, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=dados, method="PUT",
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=120).read()
    except Exception as e:
        log("Não consegui guardar o resultado no armazenamento:", repr(e)[:200])
    return res


def handler(job):
    return guardar_resultado(job.get("input") or {}, _handler(job))


def _handler(job):
    t0 = time.time()
    inp = job.get("input") or {}
    avisos = []
    try:
        with tempfile.TemporaryDirectory() as pasta:
            log("Job", inp.get("id", ""), "- a obter o áudio")
            bruto = obter_audio(inp, pasta)
            pcm = os.path.join(pasta, "audio.f32")
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", bruto, "-ac", "1",
                                "-ar", "16000", "-f", "f32le", pcm], capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(pcm):
                return {"ok": False, "erro": "ffmpeg não conseguiu ler o áudio: " + r.stderr[-300:]}
            audio = np.fromfile(pcm, dtype=np.float32)
            log(f"Áudio pronto: {len(audio) / 16000 / 60:.1f} min")
            t = time.time()
            w = transcrever(audio, inp.get("lingua"), inp.get("whisper", "turbo"))
            t_whisper = time.time() - t
            log(f"Whisper feito em {t_whisper:.0f}s")
            t_oradores = None
            turnos = None
            if inp.get("diarizar", True):
                try:
                    t = time.time()
                    turnos = diarizar(audio, inp.get("hf_token", ""))
                    if turnos is None:
                        avisos.append("Sem separação de oradores (falta HF_TOKEN ou modelo indisponível).")
                    else:
                        t_oradores = time.time() - t
                        log(f"Oradores feito em {t_oradores:.0f}s")
                except Exception as e:
                    traceback.print_exc()
                    avisos.append("Separação de oradores falhou: " + repr(e)[:200])
            linhas, n = juntar(w, turnos)
            return {"ok": True, "linhas": "\n".join(linhas) + "\n", "lingua": w["lingua"],
                    "duracao": w["duracao"], "oradores": n, "avisos": avisos,
                    "gpu": nome_gpu(), "whisper": MODELOS_WHISPER.get(inp.get("whisper", "turbo"), "large-v3-turbo"),
                    "t_whisper": t_whisper, "t_oradores": t_oradores,
                    "segundos": time.time() - t0}
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "erro": repr(e)[:500], "segundos": time.time() - t0}


if __name__ == "__main__":
    # carregar o Whisper já no arranque do worker (o tempo de arranque é cobrado de qualquer forma)
    try:
        carregar_whisper("turbo")
    except Exception:
        traceback.print_exc()
    runpod.serverless.start({"handler": handler})
