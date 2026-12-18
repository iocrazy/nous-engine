import { useState } from 'react'
import type { Folder } from '../api'

type Props = {
  folders: Folder[]
  total: number
  /** '' = 全部素材 */
  selected: string
  busy: boolean
  onSelect: (id: string) => void
  onCreate: (name: string) => void
  onRename: (id: string, name: string) => void
  onDelete: (folder: Folder) => void
}

export default function FolderList({ folders, total, selected, busy, onSelect, onCreate, onRename, onDelete }: Props) {
  const [newName, setNewName] = useState('')
  const [renaming, setRenaming] = useState('')
  const [renameValue, setRenameValue] = useState('')

  return (
    <nav className="training-folders" aria-label="文件夹">
      <h2>文件夹</h2>
      <ul>
        <li>
          <button type="button" aria-pressed={selected === ''} onClick={() => onSelect('')}>
            <span>全部素材</span><small>{total}</small>
          </button>
        </li>
        {folders.map(folder => (
          <li key={folder.id}>
            {renaming === folder.id ? (
              <form onSubmit={e => {
                e.preventDefault()
                if (renameValue.trim()) onRename(folder.id, renameValue.trim())
                setRenaming('')
              }}>
                <input aria-label="文件夹新名称" value={renameValue} maxLength={120} autoFocus
                  onChange={e => setRenameValue(e.target.value)} />
                <button disabled={!renameValue.trim() || busy}>确定</button>
                <button type="button" onClick={() => setRenaming('')}>取消</button>
              </form>
            ) : (
              <>
                <button type="button" aria-pressed={selected === folder.id} onClick={() => onSelect(folder.id)}>
                  <span>{folder.name}</span><small>{folder.count}</small>
                </button>
                <button type="button" aria-label={`重命名文件夹 ${folder.name}`} disabled={busy}
                  onClick={() => { setRenaming(folder.id); setRenameValue(folder.name) }}>改名</button>
                <button type="button" aria-label={`删除文件夹 ${folder.name}`} disabled={busy}
                  onClick={() => onDelete(folder)}>删除</button>
              </>
            )}
          </li>
        ))}
      </ul>
      <form className="training-inline-form" onSubmit={e => {
        e.preventDefault()
        if (!newName.trim()) return
        onCreate(newName.trim())
        setNewName('')
      }}>
        <input aria-label="新建文件夹" placeholder="新文件夹名称" value={newName} maxLength={120}
          onChange={e => setNewName(e.target.value)} />
        <button disabled={!newName.trim() || busy}>新建</button>
      </form>
    </nav>
  )
}
