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
