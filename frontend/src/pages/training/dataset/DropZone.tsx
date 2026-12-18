import { useState, type ReactNode } from 'react'

type Props = {
  /** Files dropped here (folders dropped from the OS arrive empty and are ignored). */
  onFiles: (files: File[]) => void
  disabled?: boolean
  className?: string
  children: ReactNode
}

/** A region that takes files dragged in from the desktop; highlights while files hover over it. */
export default function DropZone({ onFiles, disabled = false, className, children }: Props) {
  const [over, setOver] = useState(false)
  const files = (event: React.DragEvent) => [...event.dataTransfer.items].some(item => item.kind === 'file')
  return (
    <div className={className} data-drop={over || undefined}
      onDragOver={event => {
        if (disabled || !files(event)) return
        event.preventDefault()
        setOver(true)
      }}
      onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false) }}
      onDrop={event => {
        if (disabled) return
        event.preventDefault()
        setOver(false)
        const dropped = [...event.dataTransfer.files]
        if (dropped.length) onFiles(dropped)
      }}>
      {children}
    </div>
  )
}
