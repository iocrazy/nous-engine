import { slotForFolder } from './groups'

export type ImportItem = {
  image: File
  caption: File | undefined
  /** Folder name to file the image under, or null for no folder. */
  folder: string | null
}

const pathOf = (file: File) => file.webkitRelativePath || file.name
const dirOf = (path: string) => path.slice(0, Math.max(0, path.lastIndexOf('/')))
const stemOf = (path: string) => path.slice(path.lastIndexOf('/') + 1).replace(/\.[^.]+$/, '')
const keyOf = (path: string) => `${dirOf(path)}\0${stemOf(path)}`
const isTxt = (file: File) => /\.txt$/i.test(file.name)

/**
 * Pairs each TXT with the image of the same directory and stem. With `subfolders`, an image at least one
 * directory below the chosen root goes into the folder named by the second path segment; files directly
 * in the root get none.
 */
export function planImport(files: File[], subfolders: boolean): { items: ImportItem[]; unmatched: string[] } {
  const txt = new Map(files.filter(isTxt).map(file => [keyOf(pathOf(file)), file]))
  const images = files.filter(file => !isTxt(file))
  const imageKeys = new Set(images.map(file => keyOf(pathOf(file))))
  const items = images.map(image => {
    const segments = pathOf(image).split('/')
    return {
      image, caption: txt.get(keyOf(pathOf(image))),
      folder: subfolders && segments.length >= 3 ? segments[1] : null,
    }
  })
  const unmatched = [...txt].filter(([key]) => !imageKeys.has(key)).map(([, file]) => pathOf(file))
  return { items, unmatched }
}

export type EditImportItem = { image: File; caption: File | undefined; slot: number }

/**
 * Edit-dataset import. With `fixedSlot` (a column's own upload) every image goes to that slot; otherwise the
 * first-level folder picks it (`slotForFolder`) and images it cannot place are counted in `skipped`.
 * Same-name TXT become captions only for outputs (slot 0).
 */
export function planEditImport(files: File[], slots: string[], fixedSlot: number | null) {
  const { items, unmatched } = planImport(files, fixedSlot === null)
  const routed: EditImportItem[] = []
  let skipped = 0
  for (const { image, caption, folder } of items) {
    const slot = fixedSlot ?? (folder === null ? null : slotForFolder(folder, slots))
    if (slot === null) skipped++
    else routed.push({ image, caption: slot === 0 ? caption : undefined, slot })
  }
  return { items: routed, skipped, unmatched }
}

/** Text of a same-name TXT sidecar ('' when there is none). */
export async function captionSidecar(file: File | undefined) {
  if (!file) return ''
  if (file.size > 32 * 1024) throw new Error(`${file.name} 超过 TXT 大小限制`)
  return (await file.text()).trim()
}
