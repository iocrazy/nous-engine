"""Fish Audio Drama 3 as a ComfyUI node whose VRAM is managed by ComfyUI.

The model (about 42 GiB) registers with ComfyUI's model manager, so any other workflow that
needs the memory makes ComfyUI move it out, and the next speech request brings it back. Moving
out means one of two things, decided at that moment by how much system RAM is free:

- parked in RAM (about 17 s out, 5 s back) when RAM is plentiful;
- released entirely (reloaded from disk next time, about 25 s) when parking would leave less
  than ``NOUS_DRAMA3_RAM_HEADROOM_GB`` of RAM available.

ComfyUI must run with ``--disable-cuda-malloc``: the model's FP8 Triton kernels cannot read
pointers handed out by the cudaMallocAsync allocator and abort the process during warm-up.

Required environment: ``NOUS_FISH_SPEECH_DIR`` (the prepared fish-speech checkout) and
``NOUS_DRAMA3_MODEL_DIR`` (the model directory).
"""
from __future__ import annotations

import gc
import logging
import os
import sys
import time
import uuid

import torch

import comfy.model_management as mm
import comfy.model_patcher
import folder_paths

from .policy import GIB, VRAM_BYTES, can_park_in_ram, parse_references, ram_available_bytes

log = logging.getLogger("nous_drama3")
SAMPLE_RATE = 44100


def _env_dir(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value or not os.path.isdir(value):
        raise RuntimeError(f"{name} is not set to an existing directory")
    return value


#: Reference clips of the request being generated, keyed by the token handed to fish-speech.
_clips: dict[bytes, tuple[torch.Tensor, int]] = {}


def read_clip_file(path: str) -> tuple[torch.Tensor, int]:
    """An audio file -> (mono float32 tensor of shape [1, n], its sample rate).

    Opened by path on purpose. fish-speech's own loader calls ``torchaudio.load``, which from
    torchaudio 2.9 on needs torchcodec (absent from ComfyUI's environment), and soundfile's
    in-memory reading goes through cffi callbacks, which fail inside ComfyUI with a libffi
    version mismatch. soundfile reads what the voice library accepts: WAV, FLAC, OGG, MP3.
    """
    import soundfile as sf

    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(wave).mean(dim=1, keepdim=True).T, int(rate)


def decode_reference(token: bytes, sample_rate: int):
    """Stands in for fish-speech's ``load_audio``: the token names a clip already decoded here."""
    import torchaudio

    wave, original = _clips[token]
    if original != sample_rate:
        wave = torchaudio.transforms.Resample(orig_freq=original, new_freq=sample_rate)(wave)
    return wave.squeeze(0).numpy()


class _Holder(torch.nn.Module):
    """What ComfyUI's patcher points at. Emptied when the model is released."""

    def fill(self, lm, codec):
        self.lm, self.codec = lm, codec

    def empty(self):
        self._modules.clear()


class Drama3Patcher(comfy.model_patcher.ModelPatcher):
    """All-or-nothing: on the GPU, parked in RAM, or released."""

    def __init__(self, runtime: "Runtime"):
        super().__init__(runtime.holder, mm.get_torch_device(), mm.unet_offload_device(), size=VRAM_BYTES)
        self.runtime = runtime

    def model_size(self): return VRAM_BYTES
    def loaded_size(self): return VRAM_BYTES if self.runtime.state == "gpu" else 0
    def current_loaded_device(self):
        return self.load_device if self.runtime.state == "gpu" else self.offload_device
    def model_patches_to(self, device): pass
    def model_patches_models(self): return []
    def model_dtype(self): return torch.bfloat16
    def lowvram_patch_counter(self): return 0
    def is_dynamic(self): return False
    def is_clone(self, other): return other is self
    def clone(self, *args, **kwargs): return self

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        was = self.runtime.state == "gpu"
        self.runtime.to_gpu()
        return 0 if was else VRAM_BYTES

    def partially_unload(self, device_to, memory_to_free=0, *args, **kwargs):
        was = self.runtime.state == "gpu"
        self.runtime.leave_gpu()
        return VRAM_BYTES if was else 0

    def detach(self, unpatch_all=True):
        # unpatch_all=False is ComfyUI re-registering the same model: nothing to move.
        if unpatch_all:
            self.runtime.leave_gpu()
        return self.model

    def patch_model(self, *args, **kwargs):
        self.runtime.to_gpu()
        return self.model

    def unpatch_model(self, *args, **kwargs):
        self.runtime.leave_gpu()


class Runtime:
    """The loaded model plus fish-speech's own serving objects. One per ComfyUI process."""

    def __init__(self):
        self.holder = _Holder()
        self.state = "released"   # gpu | ram | released
        self.manager = None
        self.patcher = Drama3Patcher(self)

    def _load_from_disk(self):
        if torch.cuda.get_allocator_backend() != "native":
            # Loading anyway would abort the whole ComfyUI process during warm-up, not just this node.
            raise RuntimeError("Drama 3 needs ComfyUI started with --disable-cuda-malloc")
        fish, model_dir = _env_dir("NOUS_FISH_SPEECH_DIR"), _env_dir("NOUS_DRAMA3_MODEL_DIR")
        started = time.time()
        if fish not in sys.path:
            sys.path.insert(0, fish)
        from omegaconf import OmegaConf
        if OmegaConf.has_resolver("eval"):  # another custom node may have registered this name first
            OmegaConf.clear_resolver("eval")
        import fish_speech.models.text2semantic.inference as inference
        from tools.server.model_manager import ModelManager

        captured, original = {}, inference.init_model

        def capture(*args, **kwargs):
            model, decode = original(*args, **kwargs)
            captured["lm"] = model
            return model, decode

        inference.init_model = capture
        try:
            mm.free_memory(VRAM_BYTES + 2 * GIB, mm.get_torch_device())
            self.manager = ModelManager(
                mode="tts", device="cuda:0", half=False, compile=False, llama_checkpoint_path=model_dir,
                decoder_checkpoint_path=None, decoder_config_name="modded_dac_vq")
        finally:
            inference.init_model = original
        self.manager.tts_inference_engine.load_audio = decode_reference
        self.holder.fill(captured["lm"], self.manager.decoder_model)
        self.state = "gpu"
        log.warning("Drama 3 loaded from disk in %.1fs", time.time() - started)

    def _move(self, device):
        with torch.inference_mode():
            # The decode graphs captured fixed GPU addresses; they are re-captured on next use.
            self.holder.lm.decode_graphs = None
            self.holder.to(device)

    def to_gpu(self):
        if self.state == "gpu":
            return
        started = time.time()
        if self.state == "released":
            self._load_from_disk()
            return
        self._move(self.patcher.load_device)
        self.state = "gpu"
        log.warning("Drama 3 restored from RAM in %.1fs", time.time() - started)

    def leave_gpu(self):
        if self.state != "gpu":
            return
        started = time.time()
        headroom = float(os.environ.get("NOUS_DRAMA3_RAM_HEADROOM_GB", "24"))
        available = ram_available_bytes()
        if can_park_in_ram(available, headroom):
            self._move(self.patcher.offload_device)
            self.state = "ram"
            torch.cuda.empty_cache()
            log.warning("Drama 3 parked in RAM in %.1fs", time.time() - started)
            return
        self.release()
        log.warning("Drama 3 released in %.1fs (only %.0f GiB RAM available, headroom %.0f GiB)",
                    time.time() - started, available / GIB, headroom)

    def release(self):
        """Drop the model entirely: stop fish-speech's worker thread, which owns a reference."""
        manager, self.manager = self.manager, None
        if manager is not None:
            manager.llama_queue.put(None)
            manager.tts_inference_engine = None
            manager.decoder_model = None
        self.holder.empty()
        self.state = "released"
        for _ in range(20):  # the worker thread lets go of the model a moment after the sentinel
            gc.collect()
            torch.cuda.empty_cache()
            if torch.cuda.memory_allocated() < 2 * GIB:
                break
            time.sleep(0.25)


_runtime: Runtime | None = None


def runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime


class NousDrama3Speak:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.1, "max": 1.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.7, "min": 0.1, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 30, "min": 1, "max": 200}),
                "max_new_tokens": ("INT", {"default": 0, "min": 0, "max": 2048,
                                           "tooltip": "Frames per chunk; 0 keeps the model default."}),
                "single_chunk": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "reference_audio": ("AUDIO",),
                "reference_text": ("STRING", {"multiline": True, "default": ""}),
                "references": ("STRING", {"multiline": True, "default": "",
                                          "tooltip": 'JSON list: [{"file": "name in input dir", "text": "...", "speaker": 0}]'}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "speak"
    CATEGORY = "nous/audio"
    OUTPUT_NODE = True

    def speak(self, text, seed, temperature, top_p, top_k, max_new_tokens, single_chunk,
              reference_audio=None, reference_text="", references=""):
        import numpy as np
        import soundfile as sf

        if not text.strip():
            raise ValueError("text is empty")
        _clips.clear()
        clips = []

        def add(wave: torch.Tensor, rate: int, text: str, speaker: int | None = None):
            token = f"nous-clip-{len(clips)}".encode()
            _clips[token] = (wave, rate)
            clip = {"audio": token, "text": text}
            if speaker is not None:
                clip["speaker"] = speaker
            clips.append(clip)

        if reference_audio is not None:
            if not reference_text.strip():
                raise ValueError("reference_audio needs reference_text (its exact transcript)")
            add(reference_audio["waveform"][0].mean(dim=0, keepdim=True).float().cpu(),
                int(reference_audio["sample_rate"]), reference_text.strip())
        for ref in parse_references(references):
            path = os.path.join(folder_paths.get_input_directory(), ref["file"])
            if not os.path.isfile(path):
                raise ValueError(f"reference file not found in the input directory: {ref['file']}")
            add(*read_clip_file(path), ref["text"], ref["speaker"])

        rt = runtime()
        started = time.time()
        mm.load_models_gpu([rt.patcher])  # ComfyUI makes room, then the model is brought back
        ready = time.time() - started

        from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
        from tools.server.inference import inference_wrapper

        request = ServeTTSRequest(
            text=text, format="wav", seed=seed, temperature=temperature, top_p=top_p, top_k=top_k,
            single_chunk=single_chunk, max_new_tokens=max_new_tokens or None,
            references=[ServeReferenceAudio(**clip) for clip in clips])
        started = time.time()
        try:
            chunks = list(inference_wrapper(request, rt.manager.tts_inference_engine))
        finally:
            _clips.clear()
        wave = np.concatenate([np.asarray(c).reshape(-1) for c in chunks]).astype("float32")
        log.warning("Drama 3 spoke %.2fs of audio (ready in %.1fs, generated in %.1fs, %d reference clips)",
                    len(wave) / SAMPLE_RATE, ready, time.time() - started, len(clips))

        name = f"nous_drama3_{uuid.uuid4().hex}.wav"
        sf.write(os.path.join(folder_paths.get_temp_directory(), name), wave, SAMPLE_RATE, subtype="PCM_16")
        audio = {"waveform": torch.from_numpy(wave)[None, None, :], "sample_rate": SAMPLE_RATE}
        return {"ui": {"audio": [{"filename": name, "subfolder": "", "type": "temp"}]}, "result": (audio,)}


NODE_CLASS_MAPPINGS = {"NousDrama3Speak": NousDrama3Speak}
NODE_DISPLAY_NAME_MAPPINGS = {"NousDrama3Speak": "Drama 3 Speak (nous)"}
