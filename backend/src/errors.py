"""OpenAI-style error classes for nous-engine.

Raise these from route handlers or services; the global exception handlers in
``src.api.main`` serialize them into ``{"error": {"message", "type", "code",
"param", "request_id"}}`` and set the right HTTP status.

New code should prefer these over ``HTTPException`` — they carry ``code`` and
``param`` fields that survive into the response.
"""

from __future__ import annotations


class NousError(Exception):
    """Base class. Subclasses declare ``type`` and ``http_status``.

    Stripe-style structured envelope: every error carries ``message``,
    optional ``code`` (machine-readable), optional ``fix`` (one-line
    actionable hint for the caller), optional ``doc_url`` (deep link
    to docs). plan-devex-review D3.1 = B requires every service error
    follow this shape so caller code can ``if e.type == "lora_not_found":``
    program around it.
    """

    type: str = "api_error"
    http_status: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        param: str | None = None,
        fix: str | None = None,
        doc_url: str | None = None,
        request_id: str | None = None,
    ):
        self.message = message
        self.code = code
        self.param = param
        self.fix = fix
        self.doc_url = doc_url
        self.request_id = request_id
        super().__init__(message)

    def to_dict(self) -> dict:
        err: dict = {"message": self.message, "type": self.type}
        if self.code:
            err["code"] = self.code
        if self.param:
            err["param"] = self.param
        if self.fix:
            err["fix"] = self.fix
        if self.doc_url:
            err["doc_url"] = self.doc_url
        if self.request_id:
            err["request_id"] = self.request_id
        return {"error": err}


class InvalidRequestError(NousError):
    type = "invalid_request_error"
    http_status = 400


class AuthenticationError(NousError):
    type = "authentication_error"
    http_status = 401


class PermissionError(NousError):  # noqa: A001 — shadow builtin on purpose
    type = "permission_error"
    http_status = 403


class NotFoundError(NousError):
    type = "not_found_error"
    http_status = 404


class RateLimitError(NousError):
    type = "rate_limit_error"
    http_status = 429


class APIError(NousError):
    type = "api_error"
    http_status = 500


class ConflictError(NousError):
    # Matches main.py _HTTP_STATUS_TO_ERROR[409] -> InvalidRequestError type
    type = "invalid_request_error"
    http_status = 409


class ServiceUnavailableError(NousError):
    """503 — model still loading, OOM, transient inference failure, etc."""

    type = "service_unavailable"
    http_status = 503


class UnprocessableError(NousError):
    """422 — 请求结构合法,但语义上不可用(空 Skill、字段选错等)。"""

    type = "invalid_request_error"
    http_status = 422


class BadGatewayError(NousError):
    """502 — 上游答了,但答案不可用(空输出、被截断、结构不对)。"""

    type = "upstream_error"
    http_status = 502


class ModelNotFoundError(NotFoundError):
    """Adapter requested for a model id that has no spec (yaml or scan miss).

    Surfaces as 404 with code='model_not_found'. Image / LLM / TTS service
    routes raise this when caller's `model_key` doesn't resolve.
    """

    def __init__(self, model_id: str, **kwargs):
        super().__init__(
            f"model {model_id!r} not found",
            code="model_not_found",
            param="model_key",
            fix="Check available models via GET /api/v1/engines",
            **kwargs,
        )


class ModelLoadError(ServiceUnavailableError):
    """Model spec exists but load failed (recorded in model_manager._load_failures).

    Surfaces as 503. Caller can retry after admin intervention.
    """

    def __init__(self, model_id: str, reason: str, **kwargs):
        super().__init__(
            f"model {model_id!r} failed to load: {reason}",
            code="model_load_failed",
            param="model_key",
            fix="Check backend logs; admin must call load_model explicitly to retry",
            **kwargs,
        )


class GpuBusyError(ModelLoadError):
    """加载因卡忙而没做(GPU 1 让位:等 ComfyUI / 等别的加载超时,或腾完仍不够)。

    暂时的:`ModelManager.get_loaded_adapter` / `get_or_load` 照样抛给调用方,但**不记进**
    `_load_failures`,下一次调用重新尝试;`/warmup` 也不把它当成要 retry=true 的失败。是
    ModelLoadError 的子类,503 映射照旧;`code` 是自己的 `gpu_busy`,调用方据此区分「稍后再试」
    与真的加载失败(`model_load_failed`)。

    `kind`:`"timeout"` = 等别的加载 / ComfyUI 渲染超时;`"full"` = 腾完也放不下。对 API key 调用方
    只报这一类(message 里有别的模型名和显存数字,只给管理员看)。
    """

    def __init__(self, model_id: str, reason: str, *, kind: str = "full", **kwargs):
        super().__init__(model_id, reason, **kwargs)
        self.kind = kind
        self.code = "gpu_busy"
        self.fix = "The GPU is busy; the next call retries the load"


class ModelNotReadyError(ServiceUnavailableError):
    """503 — 模型已授权给该 key 但当前未加载(含 loading 中)。

    spec 2026-09-05 §5:数据面对放置只读,未就绪即刻拒绝,绝不在请求路径上加载。
    `ready_models` = 该 key 已授权 ∩ 当前已加载 的服务名(调用方能拿到时才带)。
    """

    type = "model_not_ready"

    def __init__(self, model: str, *, ready_models: list[str] | None = None, **kw):
        super().__init__(
            f"model '{model}' is not loaded; see GET /v1/models for ready models",
            code="model_not_ready",
            param="model",
            fix="GET /v1/models lists the models that are ready right now; loading is a control-plane action",
            **kw,
        )
        self.ready_models = ready_models

    def to_dict(self) -> dict:
        d = super().to_dict()
        if self.ready_models is not None:
            d["error"]["ready_models"] = list(self.ready_models)
        return d


class EngineUnloadRefusedError(ConflictError):
    """409 — unload 被拒,且拒绝理由带结构化的「谁在引用它」。

    spec 2026-09-05 §8 要的是可编程的 `referenced_by`,不是只把引用者拼进 message
    里让调用方去正则(2026-09-05 复审)。做法与 ModelNotReadyError 的 `ready_models`
    同构:字段非 None 才出现在 error body 里,老调用方读 message 照旧不受影响。
    """

    def __init__(self, message: str, *, referenced_by: list[str] | None = None, **kw):
        super().__init__(message, **kw)
        self.referenced_by = referenced_by

    def to_dict(self) -> dict:
        d = super().to_dict()
        if self.referenced_by is not None:
            d["error"]["referenced_by"] = list(self.referenced_by)
        return d
