import { describe, expect, it } from 'vitest'
import { planEditImport, planImport } from './importPlan'

function file(name: string, path?: string) {
  const f = new File(['x'], name)
  if (path) Object.defineProperty(f, 'webkitRelativePath', { value: path })
  return f
}

describe('planImport', () => {
  it('pairs TXT by directory and stem, so equal stems in different folders do not cross over', () => {
    const a = file('1.jpg', 'root/cat/1.jpg')
    const b = file('1.jpg', 'root/dog/1.jpg')
    const ta = file('1.txt', 'root/cat/1.txt')
    const { items, unmatched } = planImport([a, b, ta], false)
    expect(items.map(item => item.caption)).toEqual([ta, undefined])
    expect(unmatched).toEqual([])
  })

  it('reports TXT files without an image in the same directory', () => {
    const { unmatched } = planImport([file('1.jpg', 'root/a/1.jpg'), file('1.txt', 'root/b/1.txt')], false)
    expect(unmatched).toEqual(['root/b/1.txt'])
  })

  it('uses the second path segment as folder only for files below the root', () => {
    const { items } = planImport([
      file('r.jpg', 'root/r.jpg'), file('c.jpg', 'root/cat/c.jpg'), file('d.jpg', 'root/cat/deep/d.jpg'),
    ], true)
    expect(items.map(item => item.folder)).toEqual([null, 'cat', 'cat'])
  })

  it('ignores directories when the option is off, and for plain file picks', () => {
    expect(planImport([file('c.jpg', 'root/cat/c.jpg')], false).items[0].folder).toBeNull()
    expect(planImport([file('c.jpg')], true).items[0].folder).toBeNull()
  })
})

describe('planEditImport', () => {
  const slots = ['人物', '背景']

  it('routes by first-level folder, keeps TXT captions only for outputs, skips unknown folders', () => {
    const out = file('1_end.png', 'root/output/1_end.png')
    const outTxt = file('1_end.txt', 'root/output/1_end.txt')
    const inp = file('1_a.png', 'root/人物/1_a.png')
    const inTxt = file('1_a.txt', 'root/人物/1_a.txt')
    const bg = file('1_b.png', 'root/input_2/1_b.png')
    const misc = file('x.png', 'root/misc/x.png')
    const loose = file('y.png', 'root/y.png')
    const plan = planEditImport([out, outTxt, inp, inTxt, bg, misc, loose], slots, null)
    expect(plan.items.map(item => [item.image.name, item.slot, item.caption?.name])).toEqual([
      ['1_end.png', 0, '1_end.txt'], ['1_a.png', 1, undefined], ['1_b.png', 2, undefined],
    ])
    expect(plan.skipped).toBe(2)
    expect(plan.unmatched).toEqual([])
  })

  it('sends everything to a fixed slot, whatever the folders are called', () => {
    const a = file('1_a.png', 'root/misc/1_a.png')
    const t = file('1_a.txt', 'root/misc/1_a.txt')
    expect(planEditImport([a, t], slots, 2).items.map(item => [item.slot, item.caption])).toEqual([[2, undefined]])
    expect(planEditImport([a, t], slots, 0).items.map(item => [item.slot, item.caption])).toEqual([[0, t]])
  })
})
