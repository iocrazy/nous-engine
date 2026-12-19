type Props = {
  base: string
  lora: string
  /** Position of the divider, 0–100 (% from the left); the LoRA image shows right of it. */
  divider: number
  setDivider: (value: number) => void
  /** Alt text of the left and right image; the slider's label joins them. Defaults to 底模样图 / LoRA 样图. */
  labels?: [string, string]
  sliderLabel?: string
}

/** Base model vs LoRA image, one over the other, with a slider moving the divider. */
export default function Compare({
  base, lora, divider, setDivider, labels = ['底模样图', 'LoRA 样图'], sliderLabel = '底模 / LoRA 对比',
}: Props) {
  return (
    <>
      <div className="training-compare">
        <img src={base} alt={labels[0]} />
        <img src={lora} alt={labels[1]} style={{ clipPath: `inset(0 0 0 ${divider}%)` }} />
        <span aria-hidden style={{ left: `${divider}%` }} />
      </div>
      <label>{sliderLabel}<input type="range" min={0} max={100} value={divider}
        onChange={e => setDivider(e.target.valueAsNumber)} /></label>
    </>
  )
}
