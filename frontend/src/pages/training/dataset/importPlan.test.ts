import { describe, expect, it } from 'vitest'
import { planImport } from './importPlan'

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
