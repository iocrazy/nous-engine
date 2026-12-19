import { useState } from 'react'
import { useUpdateLaunchParams, type LaunchParamsBody } from '../../api/vllm'
// 常量与纯函数放同目录的 launchParams.ts:本文件只导出组件。
// 组件文件里再导出别的东西会让 Fast Refresh 失效(react-refresh/only-export-components,
// CI 的 lint 是 error 不是 warning)。
import { CTX_PRESETS, sanitizeLaunchParams, type NumericKey } from './launchParams'

/**
 * 「恢复默认」= 发 `{key: null}` 清除该覆盖、回退 models.d 的 yaml 值。
 * 三态的后端从 Task 2/4 起就支持,**前端一直没发过** —— 于是用户改了 max_model_len
 * 之后没有任何办法退回默认,只能再猜一个值填回去(2026-09-22 复查 N5)。
 *
 * ⚠️ **定义在模块顶层,不在 LaunchParamsEditor 的函数体里**:在 render 期间定义组件,
 * 每次渲染都是一个新的组件类型,React 会卸载重建整棵子树(状态丢失 + 闪烁);
 * eslint 的 `Cannot create components during render` 就是 error 级别拦这个。
 */
function ResetButton({
  k,
  overridden,
  disabled,
  onReset,
}: {
  k: keyof LaunchParamsBody
  overridden: string[]
  disabled: boolean
  onReset: (k: keyof LaunchParamsBody) => void
}) {
  if (!overridden.includes(k)) return null
  return (
    <button
      type="button"
      aria-label={`恢复默认 ${k}`}
      disabled={disabled}
      onClick={() => onReset(k)}
      style={{ fontSize: 11, color: 'var(--muted)' }}
    >
      恢复默认
    </button>
  )
}

export function LaunchParamsEditor({
  engineName,
  current,
  editable,
  overridden,
  choices = {},
  reloadOnChange = false,
}: {
  engineName: string
  current: Record<string, unknown>
  /**
   * 该引擎的适配器**真正消费得了**的键(后端 GET 的 `editable`)。不在里面的控件
   * 一律不渲染 —— 渲染了就是"点了不管用的按钮":写得进库、GET 报「已覆盖」、
   * 引擎行为纹丝不动(MOSS ASR / TTS 的适配器用 `**kwargs` 收尾)。
   */
  editable: string[]
  /** 哪几个键当前被运行时覆盖 —— 只有它们需要「恢复默认」。 */
  overridden: string[]
  choices?: Record<string, number[]>
  reloadOnChange?: boolean
}) {
  const update = useUpdateLaunchParams()
  const [draft, setDraft] = useState<LaunchParamsBody>({})

  const save = (patch: LaunchParamsBody, reload = false) =>
    update.mutate({
      name: engineName,
      body: patch,
      ...(reload ? { reload: true } : {}),
    })

  /**
   * 即时保存(预设按钮 / 复选框)之后必须把对应的键从 draft 里**删掉**,回落到刷新后的
   * `current`。否则:用户在输入框敲了个值(进 draft)→ 点 256K 预设(发请求,draft 里
   * 还是旧值)→ 点"保存"(把 draft 的旧值发出去)→ 刚存的 256K 被悄悄覆盖。
   */
  const saveAndDropDraft = (patch: LaunchParamsBody, reload = false) => {
    save(patch, reload)
    setDraft((d) => {
      const next = { ...d }
      for (const k of Object.keys(patch) as (keyof LaunchParamsBody)[]) delete next[k]
      return next
    })
  }

  // 空输入框 → 从 draft 里删掉该键(回落 current),**不是** Number('') === 0。
  const onNumChange = (k: NumericKey) => (v: string) =>
    setDraft((d) => {
      const next = { ...d }
      if (v.trim() === '') delete next[k]
      else next[k] = Number(v)
      return next
    })

  const num = (k: NumericKey) =>
    (draft[k] as number | undefined) ?? (current[k] as number | undefined) ?? ''

  const can = (k: keyof LaunchParamsBody) => editable.includes(k)
  const sleepOn = Boolean(current.sleep_on_yield)

  const basalt = can('vram_reserve_mib')
  const onReset = (k: keyof LaunchParamsBody) =>
    saveAndDropDraft(
      { [k]: null } as LaunchParamsBody,
      basalt || (k === 'max_model_len' && reloadOnChange),
    )
  // 四个 ResetButton 的公共入参,免得每处重复三行。
  const resetProps = { overridden, disabled: update.isPending, onReset }

  const payload = sanitizeLaunchParams(draft)
  const validBasaltInputs = !basalt || (
    Object.keys(payload).length === Object.keys(draft).length &&
    Number(num('max_model_len')) <= 1048576 &&
    Number(num('vram_reserve_mib')) >= 128 &&
    Number(num('vram_reserve_mib')) <= 1048576
  )
  const canSave = validBasaltInputs && Object.keys(payload).length > 0
  const contextPresets = choices.max_model_len?.map((value) => ({
    label: value === 524288 ? '512K' : value === 262144 ? '256K' : value === 8192 ? '8K' : `${value}`,
    value,
  })) ?? CTX_PRESETS
  const fixedContextPresets = Boolean(choices.max_model_len?.length)

  return (
    <div style={{ display: 'grid', gap: 10, fontSize: 12 }}>
      {can('max_model_len') && (
      <div>
        <label style={{ display: 'block', marginBottom: 4 }}>
          上下文长度 (max_model_len)
        </label>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          {!fixedContextPresets && <input
            type="number"
            aria-label="max_model_len"
            value={num('max_model_len')}
            onChange={(e) => onNumChange('max_model_len')(e.target.value)}
            style={{ width: 110 }}
          />}
          {contextPresets.map((p) => (
            <button
              key={p.value}
              type="button"
              disabled={update.isPending}
              onClick={() => {
                if (basalt) setDraft(previous => ({ ...previous, max_model_len: p.value }))
                else saveAndDropDraft({ max_model_len: p.value }, reloadOnChange)
              }}
            >
              {p.label}
            </button>
          ))}
          <ResetButton k="max_model_len" {...resetProps} />
        </div>
        <p style={{ color: 'var(--muted)', marginTop: 4 }}>
          {basalt
            ? '上下文最多 1,048,576 个 token。实际容量取决于可用显存。'
            : fixedContextPresets
            ? '切换 Strata 档位会在模型已加载时自动卸载并重新加载;有推理请求时会拒绝切换。'
            : <>上下文与并发此消彼长:同样的 KV 池,长度减半则并发翻倍。
              调大可能因 KV 装不下而<strong>起不来</strong>(vLLM 启动时会拒绝),失败原因会显示在本窗口顶部。</>}
        </p>
      </div>
      )}

      {basalt && (
        <div>
          <label>
            预留显存（MiB）
            <input
              type="number"
              min={128}
              max={1048576}
              value={num('vram_reserve_mib')}
              onChange={event => onNumChange('vram_reserve_mib')(event.target.value)}
              style={{ width: 110, marginLeft: 6 }}
            />
          </label>
          <ResetButton k="vram_reserve_mib" {...resetProps} />
          <p className="mt-1 text-[var(--muted)]">Basalt 会为其他程序留出这部分显存。最少 128 MiB。</p>
          {!validBasaltInputs && <p role="alert">请填写范围内的正整数。</p>}
        </div>
      )}

      {can('max_num_seqs') && (
      <>
      {/* 「恢复默认」一律放在 <label> **外面**:label 内的点击会转发给被标注的控件,
          放进去等于点一下既清覆盖又顺手改了那个控件的值。 */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <label>
          最大并发序列 (max_num_seqs)
          <input
            type="number"
            aria-label="max_num_seqs"
            value={num('max_num_seqs')}
            onChange={(e) => onNumChange('max_num_seqs')(e.target.value)}
            style={{ width: 90, marginLeft: 6 }}
          />
        </label>
        <ResetButton k="max_num_seqs" {...resetProps} />
      </div>
      <p style={{ color: 'var(--muted)', marginTop: -6 }}>
        这是<strong>调度上限,不是并发驱动力</strong> —— 真实并发由 KV 池决定,只调大它不给 KV 没有提升。
      </p>
      </>
      )}

      {can('max_num_batched_tokens') && (
      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <label>
          单批最大 token (max_num_batched_tokens)
          <input
            type="number"
            aria-label="max_num_batched_tokens"
            value={num('max_num_batched_tokens')}
            onChange={(e) => onNumChange('max_num_batched_tokens')(e.target.value)}
            style={{ width: 90, marginLeft: 6 }}
          />
        </label>
        <ResetButton k="max_num_batched_tokens" {...resetProps} />
      </div>
      )}

      {can('enable_prefix_caching') && (
      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <input
            type="checkbox"
            checked={Boolean(
              draft.enable_prefix_caching ?? current.enable_prefix_caching,
            )}
            disabled={update.isPending}
            onChange={(e) =>
              saveAndDropDraft({ enable_prefix_caching: e.target.checked })
            }
          />
          Prefix Caching(共享 system prompt 时跳过重复 prefill)
        </label>
        <ResetButton k="enable_prefix_caching" {...resetProps} />
      </div>
      )}

      {can('sleep_on_yield') && (
      <div style={{ borderTop: '1px solid var(--border)', paddingTop: 8, display: 'grid', gap: 6 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <input
              type="checkbox"
              aria-label="sleep_on_yield"
              checked={Boolean(draft.sleep_on_yield ?? current.sleep_on_yield)}
              disabled={update.isPending || (!sleepOn && !(Number(num('sleep_ram_gb')) > 0))}
              onChange={(e) => {
                const ram = Number(num('sleep_ram_gb'))
                saveAndDropDraft(
                  e.target.checked && draft.sleep_ram_gb
                    ? { sleep_on_yield: true, sleep_ram_gb: ram }
                    : { sleep_on_yield: e.target.checked },
                )
              }}
            />
            GPU 1 让位时休眠(不杀进程,下次加载几秒唤醒)
          </label>
          <ResetButton k="sleep_on_yield" {...resetProps} />
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <label>
            休眠占内存 (GiB)
            <input
              type="number"
              aria-label="sleep_ram_gb"
              min={1}
              value={num('sleep_ram_gb')}
              onChange={(e) => onNumChange('sleep_ram_gb')(e.target.value)}
              style={{ width: 70, marginLeft: 6 }}
            />
          </label>
          <ResetButton k="sleep_ram_gb" {...resetProps} />
        </div>
        <p style={{ color: 'var(--muted)', margin: 0 }}>
          只对放在 GPU 1(和 ComfyUI 共用)、不常驻的模型起作用。先填内存再勾选:不知道就填权重大小。
          第一次休眠起进程一直占这么多内存,直到被卸载。开启前请先真机试一次休眠、唤醒,确认回答正常。
          改动下次加载生效。
        </p>
      </div>
      )}

      <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
        <button
          type="button"
          disabled={update.isPending || !canSave}
          onClick={() => {
            save(payload, basalt)
            setDraft({})
          }}
        >
          {basalt ? '保存并应用' : '保存'}
        </button>
        <span style={{ color: 'var(--muted)' }}>
          {update.isPending
            ? '保存中…'
            : basalt ? '已加载的模型会重新加载。正在推理时无法应用。'
            : '已保存的改动需 unload + load 才生效;起不来时失败原因会显示在本窗口顶部'}
        </span>
      </div>

      {update.error && <p role="alert">{update.error.message}</p>}
      {!basalt && <p style={{ color: 'var(--muted)', borderTop: '1px solid var(--border)', paddingTop: 8 }}>
        显存预算不在这里 —— 走「显存预算」那栏(绝对 GiB)。
        <code>gpu_memory_utilization</code> 是「占该卡总量」的比例,换卡必须重算,
        所以不作为可编辑项。
      </p>}
    </div>
  )
}
