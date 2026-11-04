// The hero illustration: three stacked data tables (clean, corrupted, remediated) drawn with CSS 3D transforms.
// Decorative only; it shows the idea of the method, not any result.
import clsx from "clsx";

const ROWS = 6, COLS = 7;
const MISSING = new Set(["0-2", "1-5", "2-1", "3-4", "4-0", "5-3", "2-6"]);
const OUTLIER = new Set(["1-1", "4-5"]);

function Plane({ kind, z }: { kind: "baseline" | "corrupted" | "remediated"; z: number }) {
  const label = { baseline: "Baseline · clean", corrupted: "Corrupted · injected", remediated: "Remediated · repaired" }[kind];
  return (
    <div className="plane absolute inset-0" style={{ transform: `translateZ(${z}px)` }}>
      <div className={clsx("h-full w-full rounded-xl border p-3 backdrop-blur-[1px]",
        kind === "baseline" && "border-[#c6d3e8] bg-[#f3f6fb]/95",
        kind === "corrupted" && "border-[#ecc8b8] bg-[#fdf5f1]/95",
        kind === "remediated" && "border-[#bfe0d7] bg-[#f1faf7]/95")}>
        <div className="mb-2 text-[9px] font-semibold uppercase tracking-[0.14em]" style={{ color: { baseline: "#3d5a8a", corrupted: "#b8512e", remediated: "#1e7a69" }[kind] }}>{label}</div>
        <div className="grid gap-[3px]" style={{ gridTemplateColumns: `repeat(${COLS}, 1fr)` }}>
          {Array.from({ length: ROWS * COLS }, (_, i) => {
            const key = `${Math.floor(i / COLS)}-${i % COLS}`;
            const miss = MISSING.has(key), out = OUTLIER.has(key);
            let cls = "bg-[#cfd9ea]";
            if (kind === "corrupted" && miss) cls = "border border-dashed border-[#d48a6e] bg-transparent";
            else if (kind === "corrupted" && out) cls = "bg-[#d4704d]";
            else if (kind === "remediated" && (miss || out)) cls = "bg-[#6cc0ab]";
            else if (kind === "remediated") cls = "bg-[#cfe3dd]";
            else if (kind === "corrupted") cls = "bg-[#ead8cf]";
            return <div key={i} className={clsx("h-[11px] rounded-[2px]", cls)} />;
          })}
        </div>
      </div>
    </div>
  );
}

export function DataPlanes() {
  return (
    <div className="planes-scene relative mx-auto aspect-[4/3] w-full max-w-[380px]" aria-hidden>
      <div className="planes-stack absolute inset-x-[8%] inset-y-[14%]">
        <Plane kind="baseline" z={-70} />
        <Plane kind="corrupted" z={0} />
        <Plane kind="remediated" z={70} />
      </div>
    </div>
  );
}
