type Props = {
  base: string
  lora: string
  /** Position of the divider, 0–100 (% from the left); the LoRA image shows right of it. */
  divider: number
  setDivider: (value: number) => void
}

/** Base model vs LoRA image, one over the other, with a slider moving the divider. */
export default function Compare({ base, lora, divider, setDivider }: Props) {
  return (
    <>
      <div className="training-compare">
        <img src={base} alt="底模样图" />
        <img src={lora} alt="LoRA 样图" style={{ clipPath: `inset(0 0 0 ${divider}%)` }} />
        <span aria-hidden style={{ left: `${divider}%` }} />
      </div>
      <label>底模 / LoRA 对比<input type="range" min={0} max={100} value={divider}
        onChange={e => setDivider(e.target.valueAsNumber)} /></label>
    </>
  )
}
