import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import ComfyTemplateEditor, { type ComfyTemplateEditorProps } from './ComfyTemplateEditor'
import * as api from '../../api/comfyTemplates'

// ComfyTemplateEditor 保存后要 qc.invalidateQueries(...)(见组件内注释),所以现在需要
// 一个真实 QueryClientProvider 才能渲染 —— 用真实 client 包一层 wrap()。
function renderEditor(props: ComfyTemplateEditorProps) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const spy = vi.spyOn(qc, 'invalidateQueries')
  const result = render(
    <QueryClientProvider client={qc}>
      <ComfyTemplateEditor {...props} />
    </QueryClientProvider>,
  )
  return { ...result, qc, invalidateSpy: spy }
}

// React Flow rendering is exercised separately (comfyGraphLayout unit tests + real
// usage precedent in WorkflowAppEditor); mock the graph child here so editor tests
// stay fast/robust in jsdom and focus on popover/table/save logic (per task brief).
vi.mock('./ComfyTemplateGraph', () => ({
  default: ({
    nodes,
    onNodeClick,
  }: {
    nodes: Array<{ id: string; class_type: string; invalidModel?: boolean }>
    onNodeClick: (id: string) => void
  }) => (
    <div data-testid="graph-mock">
      {nodes.map((n) => (
        <button
          key={n.id}
          type="button"
          onClick={() => onNodeClick(n.id)}
          data-invalid-model={n.invalidModel ? 'true' : 'false'}
        >
          {n.class_type} #{n.id}
        </button>
      ))}
    </div>
  ),
}))

vi.mock('../../api/comfyTemplates', () => ({
  getComfyTemplate: vi.fn(),
  getSyncState: vi.fn(),
  listSavedWorkflows: vi.fn(),
  previewSavedWorkflow: vi.fn(),
  changeWorkflowSync: vi.fn(),
  getComfyHealth: vi.fn(),
  getObjectInfo: vi.fn(),
  putMapping: vi.fn(),
  reuploadComfyTemplate: vi.fn(),
  previewComfyTemplateUpdate: vi.fn(),
}))

const WORKFLOW = {
  '1': { class_type: 'LoadImage', inputs: { image: 'photo.png' } },
  '2': { class_type: 'KSampler', inputs: { pixels: ['1', 0], steps: 20, seed: 42 } },
}

function baseDetail(exposed: api.ComfyExposedParam[] = []): api.ComfyTemplateDetail {
  return {
    id: '7',
    name: 'tpl',
    service_name: 'svc-7',
    workflow_json: WORKFLOW,
    exposed_params: exposed,
  }
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(api.getComfyTemplate).mockResolvedValue(baseDetail())
  vi.mocked(api.getComfyHealth).mockResolvedValue({
    online: true, queue_depth: 0, version: '0.3.1', base_url: 'http://x', timeout_s: 30, devices: [],
  })
  vi.mocked(api.getObjectInfo).mockResolvedValue({
    KSampler: {
      input: {
        required: {
          steps: ['INT', { default: 20, min: 1, max: 150 }],
          seed: ['INT', { default: 0, min: 0, max: 999999 }],
        },
      },
    },
  })
  vi.mocked(api.putMapping).mockResolvedValue({ ok: true })
  vi.mocked(api.reuploadComfyTemplate).mockResolvedValue({ stale_keys: [] })
  vi.mocked(api.previewComfyTemplateUpdate).mockResolvedValue({
    added: [], removed: [], changed_classes: [], changed_inputs: [], stale_keys: [],
  })
})

describe('ComfyTemplateEditor', () => {
  it('uses discovered LoRA files and saves the selected visibility modes', async () => {
    vi.mocked(api.getComfyTemplate).mockResolvedValue({
      ...baseDetail([
        { key: 'input_mode', type: 'string', widget: 'radio', options: [
          { value: 'text', label: '文生图' },
          { value: 'edit', label: '编辑图片' },
        ], comfy_node_id: '1', comfy_input: 'mode' },
        { key: 'lora_01', type: 'string', default: 'None', options: ['None'], required: true,
          comfy_node_id: '3', comfy_input: 'lora_01' },
      ]),
      workflow_json: {
        '1': { class_type: 'ModeNode', inputs: { mode: 'text' } },
        '3': { class_type: 'Lora Loader Stack (rgthree)', inputs: { lora_01: 'None' } },
      },
    })
    vi.mocked(api.getObjectInfo).mockResolvedValue({
      'Lora Loader Stack (rgthree)': { input: { required: { lora_01: [['None', 'qwen2.1/new.safetensors']] } } },
    })
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('Lora Loader Stack (rgthree) #3'))
    const select = await screen.findByRole('combobox', { name: 'LoRA 文件 lora_01' })
    fireEvent.change(select, { target: { value: 'qwen2.1/new.safetensors' } })
    const visibility = screen.getByRole('group', { name: '显示于' })
    fireEvent.click(within(visibility).getByRole('checkbox', { name: '文生图' }))
    expect(within(visibility).getByRole('checkbox', { name: '文生图' })).not.toBeChecked()
    expect(screen.getByRole('checkbox', { name: '显示时必填' })).toBeChecked()
    fireEvent.click(screen.getByRole('button', { name: '保存配置' }))
    await waitFor(() => expect(api.putMapping).toHaveBeenCalled())
    expect(vi.mocked(api.putMapping).mock.calls[0][1]).toEqual(expect.arrayContaining([
      expect.objectContaining({
        key: 'lora_01', default: 'qwen2.1/new.safetensors', options: ['None', 'qwen2.1/new.safetensors'],
        required: false, required_when: { input_mode: ['edit'] }, visible_when: { input_mode: ['edit'] },
      }),
    ]))
  })

  it('渲染每个节点一张卡', async () => {
    renderEditor({ templateId: '7' })
    expect(await screen.findByText('LoadImage #1')).toBeInTheDocument()
    expect(screen.getByText('KSampler #2')).toBeInTheDocument()
  })

  it('点卡片开弹窗,列出该节点原始 inputs(跳过节点引用连线)', async () => {
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    expect(await screen.findByText('steps')).toBeInTheDocument()
    expect(screen.getByText('seed')).toBeInTheDocument()
    expect(screen.queryByText('pixels')).not.toBeInTheDocument()
  })

  it('弹窗内勾选暴露 → 左侧画布预览出现该控件', async () => {
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    const stepsRow = (await screen.findByText('steps')).closest('[data-input-row]') as HTMLElement
    fireEvent.click(within(stepsRow).getByRole('checkbox', { name: /暴露/ }))
    // 汇总表已删(与预览面板重复):勾选后字段直接出现在左侧预览里
    const preview = await screen.findByTestId('canvas-preview-panel')
    await waitFor(() => expect(within(preview).getByText('steps')).toBeInTheDocument())
  })

  it('object_info 为已暴露参数预填数值范围', async () => {
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    const stepsRow = (await screen.findByText('steps')).closest('[data-input-row]') as HTMLElement
    fireEvent.click(within(stepsRow).getByRole('checkbox', { name: /暴露/ }))
    expect(within(stepsRow).getByDisplayValue('1')).toBeInTheDocument() // min
    expect(within(stepsRow).getByDisplayValue('150')).toBeInTheDocument() // max
  })

  it('seed 类整数出「随机」勾选', async () => {
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    const seedRow = (await screen.findByText('seed')).closest('[data-input-row]') as HTMLElement
    fireEvent.click(within(seedRow).getByRole('checkbox', { name: /暴露/ }))
    expect(within(seedRow).getByRole('checkbox', { name: /随机/ })).toBeInTheDocument()
  })

  it('保存调用 putMapping,payload 形状正确(comfy_node_id/comfy_input)', async () => {
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    const stepsRow = (await screen.findByText('steps')).closest('[data-input-row]') as HTMLElement
    fireEvent.click(within(stepsRow).getByRole('checkbox', { name: /暴露/ }))
    fireEvent.click(screen.getByRole('button', { name: /保存配置/ }))
    await waitFor(() => expect(api.putMapping).toHaveBeenCalled())
    const [id, params] = vi.mocked(api.putMapping).mock.calls[0]
    expect(id).toBe('7')
    expect(params).toEqual([
      expect.objectContaining({
        key: 'steps',
        comfy_node_id: '2',
        comfy_input: 'steps',
        type: 'integer',
        min: 1,
        max: 150,
      }),
    ])
  })

  it('保存成功后 invalidate 服务详情 + 服务列表缓存,切「运行」才能看到新字段', async () => {
    const { invalidateSpy } = renderEditor({ templateId: '7', serviceId: 'svc-42' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    const stepsRow = (await screen.findByText('steps')).closest('[data-input-row]') as HTMLElement
    fireEvent.click(within(stepsRow).getByRole('checkbox', { name: /暴露/ }))
    fireEvent.click(screen.getByRole('button', { name: /保存配置/ }))
    await waitFor(() => expect(api.putMapping).toHaveBeenCalled())
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['services'] })
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['service', 'svc-42'] })
  })

  it('C2/I1:选「图片/文件(上传)」类型 → putMapping payload 里 type=image 原样送出', async () => {
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    const stepsRow = (await screen.findByText('steps')).closest('[data-input-row]') as HTMLElement
    fireEvent.click(within(stepsRow).getByRole('checkbox', { name: /暴露/ }))
    fireEvent.change(within(stepsRow).getByRole('combobox'), { target: { value: 'image' } })
    fireEvent.click(screen.getByRole('button', { name: /保存配置/ }))
    await waitFor(() => expect(api.putMapping).toHaveBeenCalled())
    const [, params] = vi.mocked(api.putMapping).mock.calls.at(-1)!
    expect(params).toEqual([
      expect.objectContaining({ key: 'steps', type: 'image' }),
    ])
  })

  it('omit_when_empty:已保存的标志原样随保存送回(编辑器不抹掉)', async () => {
    vi.mocked(api.getComfyTemplate).mockResolvedValue(baseDetail([
      { key: 'ref2', label: '参考图 2', type: 'image', comfy_node_id: '1', comfy_input: 'image',
        required: false, omit_when_empty: true },
    ]))
    renderEditor({ templateId: '7' })
    await screen.findByTestId('canvas-preview-panel')
    fireEvent.click(screen.getByRole('button', { name: /保存配置/ }))
    await waitFor(() => expect(api.putMapping).toHaveBeenCalled())
    const [, params] = vi.mocked(api.putMapping).mock.calls.at(-1)!
    expect(params).toEqual([expect.objectContaining({ key: 'ref2', omit_when_empty: true, required: false })])
  })

  it('omit_when_empty:文件类字段出「未传时剪掉」勾选,勾上即同时设为非必填', async () => {
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('LoadImage #1'))
    const row = (await screen.findByText('image')).closest('[data-input-row]') as HTMLElement
    fireEvent.click(within(row).getByRole('checkbox', { name: /暴露/ }))
    expect(within(row).getByText(/photo\.png/)).toBeInTheDocument() // 原值即占位图
    // 非文件类型时不出这个开关
    expect(within(row).queryByRole('checkbox', { name: /未传时剪掉/ })).not.toBeInTheDocument()
    fireEvent.change(within(row).getByRole('combobox'), { target: { value: 'image' } })
    fireEvent.click(within(row).getByRole('checkbox', { name: /未传时剪掉/ }))
    fireEvent.click(screen.getByRole('button', { name: /保存配置/ }))
    await waitFor(() => expect(api.putMapping).toHaveBeenCalled())
    const [, params] = vi.mocked(api.putMapping).mock.calls.at(-1)!
    expect(params).toEqual([
      // default 原本是节点里烤死的占位文件名 'photo.png':不清掉的话桥永远不算「未传」,
      // 开关静默失效(后端也会 400 拒这个组合)
      expect.objectContaining({ key: 'image', type: 'image', omit_when_empty: true, required: false, default: null }),
    ])
  })

  it('omit_when_empty:binary 类型不出开关(桥不上传 binary,标了也不会剪)', async () => {
    vi.mocked(api.getComfyTemplate).mockResolvedValue(baseDetail([
      { key: 'blob', label: 'blob', type: 'binary', comfy_node_id: '1', comfy_input: 'image', required: false },
    ]))
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('LoadImage #1'))
    const row = (await screen.findByText('image')).closest('[data-input-row]') as HTMLElement
    expect(within(row).getByRole('checkbox', { name: '暴露 image' })).toBeChecked()
    expect(within(row).queryByRole('checkbox', { name: /未传时剪掉/ })).not.toBeInTheDocument()
  })

  it('sidecar 离线 → 降级提示', async () => {
    vi.mocked(api.getComfyHealth).mockResolvedValue({
      online: false, queue_depth: 0, version: '', base_url: 'http://x', timeout_s: 30, devices: [],
    })
    renderEditor({ templateId: '7' })
    expect(await screen.findByText(/离线/)).toBeInTheDocument()
  })

  it('已保存的 exposed_params 回显进左侧画布预览', async () => {
    vi.mocked(api.getComfyTemplate).mockResolvedValue(baseDetail([
      { key: 'steps', label: '步数', type: 'integer', comfy_node_id: '2', comfy_input: 'steps', min: 1, max: 150 },
    ]))
    renderEditor({ templateId: '7' })
    const preview = await screen.findByTestId('canvas-preview-panel')
    await waitFor(() => expect(within(preview).getByText('步数')).toBeInTheDocument())
  })

  it('预览画布后只绑定选中的字段，自动同步必须显式开启', async () => {
    vi.mocked(api.getComfyTemplate).mockResolvedValue({ ...baseDetail(), revision: 'r1' })
    vi.mocked(api.getSyncState).mockResolvedValue({
      path: '', revision: 'r1', fields: [], automatic: false, history: [], error: null,
    })
    vi.mocked(api.listSavedWorkflows).mockResolvedValue(['MOSS/example.json'])
    vi.mocked(api.previewSavedWorkflow).mockResolvedValue({
      digest: 'd1', fields: {
        '448.value': { title: '反推规则', current: 'published', incoming: 'draft' },
        '392.model_select': { title: '模型', current: 'Koko', incoming: 'Shockem' },
      },
    })
    vi.mocked(api.changeWorkflowSync).mockResolvedValue({ revision: 'r2' })
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByRole('button', { name: '工作流同步' }))
    await screen.findByText('MOSS/example.json')
    fireEvent.change(screen.getByLabelText('已保存的 ComfyUI 工作流'), { target: { value: 'MOSS/example.json' } })
    expect(await screen.findByText('仅保存绑定')).toBeDisabled()
    fireEvent.click(screen.getByLabelText(/反推规则/))
    const auto = screen.getByLabelText(/保存后自动同步/)
    expect(auto).not.toBeChecked()
    fireEvent.click(auto)
    fireEvent.click(screen.getByText('仅保存绑定'))
    await waitFor(() => expect(api.changeWorkflowSync).toHaveBeenCalledWith('7', {
      action: 'bind', path: 'MOSS/example.json', revision: 'r1', fields: ['448.value'], automatic: true, digest: 'd1',
    }))
  })

  it('下载原画布，已有模板只有 API 格式时下载 API 工作流', async () => {
    const source = { nodes: [{ id: 1 }], links: [[1, 1, 0, 2, 0, 'IMAGE']] }
    vi.mocked(api.getComfyTemplate)
      .mockResolvedValueOnce({ ...baseDetail(), canvas_layout: { nodes: [], groups: [], source } })
      .mockResolvedValueOnce(baseDetail())
    const createObjectURL = vi.fn(() => 'blob:workflow')
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL, revokeObjectURL: vi.fn() }))
    const downloads: string[] = []
    const anchor = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      downloads.push(this.download)
    })
    try {
      const first = renderEditor({ templateId: '7' })
      fireEvent.click(await screen.findByRole('button', { name: '下载原画布' }))
      fireEvent.click(screen.getByRole('button', { name: '下载 API JSON' }))
      first.unmount()
      renderEditor({ templateId: '8' })
      fireEvent.click(await screen.findByRole('button', { name: '下载 API JSON' }))
      expect(downloads).toEqual(['svc-7.json', 'svc-7.api.json', 'svc-7.api.json'])
      expect(createObjectURL).toHaveBeenCalledTimes(3)
    } finally {
      anchor.mockRestore()
      vi.unstubAllGlobals()
    }
  })

  it('预览更新后，必须先处理失效字段才可应用', async () => {
    const original = baseDetail([
      { key: 'gone', label: 'gone', type: 'string', comfy_node_id: '99', comfy_input: 'x' },
    ])
    vi.mocked(api.getComfyTemplate).mockResolvedValue({
      ...original, workflow_json: { ...WORKFLOW, '99': { class_type: 'OldNode', inputs: { x: '' } } },
    })
    const updated = { ...WORKFLOW, '100': { class_type: 'NewNode', inputs: {} } }
    vi.mocked(api.previewComfyTemplateUpdate).mockResolvedValue({
      added: ['100'], removed: ['99'], changed_classes: [], changed_inputs: [], stale_keys: ['gone'],
    })
    renderEditor({ templateId: '7' })

    const file = new File([JSON.stringify(updated)], 'wf.json', { type: 'application/json' })
    fireEvent.change(await screen.findByTestId('comfy-reupload-input'), { target: { files: [file] } })
    await screen.findByTestId('stale-keys-warning')
    expect(screen.getByText('#99 · OldNode')).toBeVisible()
    expect(screen.getByText('#100 · NewNode')).toBeVisible()
    expect(screen.getByText(/#99 · x · 节点已删除/)).toBeVisible()
    expect(api.reuploadComfyTemplate).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: '应用更新' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: '移除参数' }))
    fireEvent.click(screen.getByRole('button', { name: '应用更新' }))
    await waitFor(() => expect(api.reuploadComfyTemplate).toHaveBeenCalledWith('7', {
      workflow: updated, mapping: { exposed_params: [] },
    }))
    expect(await screen.findByRole('button', { name: 'NewNode #100' })).toBeVisible()
  })

  it('移除节点参数后，保存的映射不再包含该字段', async () => {
    vi.mocked(api.getComfyTemplate).mockResolvedValue(baseDetail([
      { key: 'steps', label: '步数', type: 'integer', comfy_node_id: '2', comfy_input: 'steps' },
    ]))
    renderEditor({ templateId: '7' })
    fireEvent.click(await screen.findByText('KSampler #2'))
    fireEvent.click(screen.getByRole('button', { name: '移除参数' }))
    expect(api.putMapping).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: '保存配置' }))
    await waitFor(() => expect(api.putMapping).toHaveBeenCalledWith('7', [], undefined))
  })

  // 事故背景见 workflowModelCheck.ts 头注:导入的工作流可能带着别的机器冻结下来的模型
  // 文件名,本机取值表里没有 —— 节点卡要在图上直接标出来,不用等真跑一次才炸。
  it('模型引用不在 object_info 取值表里 → 节点卡标记 invalidModel(初始加载即计算)', async () => {
    vi.mocked(api.getObjectInfo).mockResolvedValue({
      LoadImage: { input: { required: { image: [['a.png', 'b.png']] } } },
    })
    renderEditor({ templateId: '7' })
    const btn = (await screen.findByText('LoadImage #1')).closest('button')!
    expect(btn).toHaveAttribute('data-invalid-model', 'true')
    // 值在取值表里的节点不受影响
    expect(screen.getByText('KSampler #2').closest('button')).toHaveAttribute('data-invalid-model', 'false')
  })

  it('重新上传修正后的工作流 → invalidModel 标记按新内容重新计算(清掉)', async () => {
    vi.mocked(api.getObjectInfo).mockResolvedValue({
      LoadImage: { input: { required: { image: [['a.png', 'b.png']] } } },
    })
    renderEditor({ templateId: '7' })
    expect((await screen.findByText('LoadImage #1')).closest('button')).toHaveAttribute('data-invalid-model', 'true')

    const fixedWorkflow = { ...WORKFLOW, '1': { class_type: 'LoadImage', inputs: { image: 'a.png' } } }
    const file = new File([JSON.stringify(fixedWorkflow)], 'wf.json', { type: 'application/json' })
    fireEvent.change(screen.getByTestId('comfy-reupload-input'), { target: { files: [file] } })
    fireEvent.click(await screen.findByRole('button', { name: '应用更新' }))
    await waitFor(() => expect(api.reuploadComfyTemplate).toHaveBeenCalledWith('7', {
      workflow: fixedWorkflow, mapping: { exposed_params: [] },
    }))
    await waitFor(() => {
      expect(screen.getByText('LoadImage #1').closest('button')).toHaveAttribute('data-invalid-model', 'false')
    })
  })
})
